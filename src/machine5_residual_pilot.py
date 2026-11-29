import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
TARGET_MACHINE = "machine_5"
RESIDUAL_CUTOFF = pd.Timestamp("2023-07-01")
Y = "wiwnu_pct"
CORRECTION_INPUTS = [
    "VOLTS_TARGET_DEP1_A",
    "POWER_TARGET_DEP1_A",
    "POWER_TARGET_SPS_DEP1_A",
    "AMPS_TARGET_20_90_DELTA_DEP1",
    "T_DEP1_PROCESS",
]
THICKNESS = [f"RAW_VALUE_t_{i}" for i in range(1, 18)]

plan = json.loads(
    (ROOT / "results/protocol/final_evaluation_plan.json").read_text(encoding="utf-8")
)
transfer = plan["transfer"]
candidates = transfer["candidate_features"]

manifest = pd.read_csv(
    ROOT / "results/data_audit/split_manifest.csv",
    parse_dates=["runstart", "runend"],
)
source_rows = manifest["split"].eq("train") & manifest["machine"].ne(TARGET_MACHINE)
score_rows = manifest["split"].eq("validation") & manifest["machine"].eq(TARGET_MACHINE)
raw = pd.read_csv(
    ROOT / "data/raw/apc_spc_AlCu_inputs_outputs.csv",
    sep=";",
    skiprows=1,
    usecols=["wafer_id", *dict.fromkeys(candidates + CORRECTION_INPUTS + THICKNESS)],
)
data = manifest.loc[source_rows | score_rows].merge(
    raw, on="wafer_id", how="left", validate="one_to_one"
)
thickness = data[THICKNESS]
if not (np.isfinite(thickness).all(axis=1) & thickness.gt(0).all(axis=1)).all():
    raise ValueError("Some selected wafers have missing or invalid thickness readings.")
data[Y] = 100 * thickness.std(axis=1, ddof=0) / thickness.mean(axis=1)

source = data.loc[data["split"].eq("train")].copy()
score = data.loc[data["split"].eq("validation")].copy()
assert not source.empty and not score.empty
assert not source["machine"].eq(TARGET_MACHINE).any()
assert set(source["lot"]).isdisjoint(score["lot"])
assert source["runend"].max() < score["runstart"].min()

# Keep whole lots on the same side of the calibration cutoff.
lot_times = source.groupby("lot").agg(first=("runstart", "min"), last=("runend", "max"))
early_lots = lot_times.index[lot_times["last"] < RESIDUAL_CUTOFF]
late_lots = lot_times.index[lot_times["first"] >= RESIDUAL_CUTOFF]
early = source.loc[source["lot"].isin(early_lots)]
late = source.loc[source["lot"].isin(late_lots)]


def predict_rf(train, predict):
    inputs = train[candidates]
    keep = inputs.notna().mean().ge(transfer["minimum_observed_fraction"])
    if transfer["require_nonconstant_source_feature"]:
        keep &= inputs.nunique().gt(1)
    features = inputs.columns[keep]
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        RandomForestRegressor(**plan["rf_parameters"]),
    )
    model.fit(train[features], train[Y])
    return model.predict(predict[features]), len(features)


# Learn from errors on source machines left out of their own RF fits.
residual_parts = []
for machine in sorted(source["machine"].unique()):
    fit = early.loc[early["machine"].ne(machine)]
    held_out = late.loc[late["machine"].eq(machine)]
    if fit.empty or held_out.empty:
        raise ValueError(f"Insufficient calibration data for held-out machine {machine}.")
    rf_prediction, _ = predict_rf(fit, held_out)
    residual_parts.append(held_out[["machine", *CORRECTION_INPUTS]].assign(
        rf_prediction=rf_prediction,
        residual=held_out[Y].to_numpy() - rf_prediction,
    ))

calibration = pd.concat(residual_parts, ignore_index=True)
ridge_inputs = ["rf_prediction", *CORRECTION_INPUTS]
ridge = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    Ridge(alpha=10.0),
)
ridge.fit(calibration[ridge_inputs], calibration["residual"])

rf_prediction, feature_count = predict_rf(source, score)
correction_inputs = score[CORRECTION_INPUTS].assign(rf_prediction=rf_prediction)
learned_offset = ridge.predict(correction_inputs[ridge_inputs])
fixed_offset = calibration["residual"].mean()
predictions = pd.DataFrame({
    "Source mean": source[Y].mean(),
    "RF": rf_prediction,
    "RF + fixed source offset": rf_prediction + fixed_offset,
    "RF + Ridge residual": rf_prediction + learned_offset,
}, index=score.index)

errors = score[Y].to_numpy()[:, None] - predictions.to_numpy()
metrics = pd.DataFrame({
    "MAE": np.abs(errors).mean(axis=0),
    "RMSE": np.sqrt(np.square(errors).mean(axis=0)),
    "Mean actual minus predicted": errors.mean(axis=0),
}, index=predictions.columns)

print("Cross-machine residuals used for calibration (WIWNU pp):")
print(calibration.groupby("machine")["residual"].agg(["size", "mean"]).round(4))
print(f"\nHeld-out machine: {TARGET_MACHINE}, validation wafers: {len(score)}, "
      f"RF inputs: {feature_count}")
print(f"Fixed source offset: {fixed_offset:+.4f} pp")
print(f"Mean Ridge offset: {learned_offset.mean():+.4f} pp")
print(metrics.round(4).to_string())