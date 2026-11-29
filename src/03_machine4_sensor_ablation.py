import json
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


root = Path(__file__).resolve().parents[1]
results = root / "results"
sensor = "TEMP_PLATEN_SAFETY_RUN_S"

plan = json.loads(
    (results / "protocol" / "final_evaluation_plan.json").read_text(encoding="utf-8")
)
raw = pd.read_csv(
    root / "data" / "raw" / "apc_spc_AlCu_inputs_outputs.csv",
    sep=";",
    skiprows=1,
).set_index("wafer_id", verify_integrity=True)
split = pd.read_csv(results / "data_audit" / "split_manifest.csv")
is_machine4 = split["machine"].eq("machine_4")
train_ids = split.loc[split["split"].eq("train") & ~is_machine4, "wafer_id"]
val_ids = split.loc[split["split"].eq("validation") & is_machine4, "wafer_id"]

# Reapply Justin's feature screen using only the source training wafers.
transfer = plan["transfer"]
train = raw.loc[train_ids, transfer["candidate_features"]]
val = raw.loc[val_ids, train.columns]
coverage = train.notna().mean()
keep = coverage.ge(transfer["minimum_observed_fraction"]) & train.nunique().gt(1)
features = train.columns[keep].tolist()

if sensor not in features:
    raise ValueError(f"{sensor} did not pass the validation experiment's feature screen.")

# Compute the target from each wafer's 17 thickness readings.
thickness_cols = [f"RAW_VALUE_t_{i}" for i in range(1, 18)]
thickness = raw.loc[pd.concat([train_ids, val_ids]), thickness_cols]
wiwnu = 100 * thickness.std(axis=1, ddof=0) / thickness.mean(axis=1)

print(f"Source training coverage: {coverage[sensor]:.1%}")
print(f"Machine 4 validation readings: {val[sensor].count()} / {len(val)}")

rows = []
for label, columns in [
    ("keep_sensor", features),
    ("drop_sensor", [column for column in features if column != sensor]),
]:
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        RandomForestRegressor(**plan["rf_parameters"]),
    )
    model.fit(train[columns], wiwnu.loc[train_ids])
    prediction = model.predict(val[columns])
    rows.append({
        "model": label,
        "features": len(columns),
        "validation_wafers": len(val),
        "mae": mean_absolute_error(wiwnu.loc[val_ids], prediction),
    })

summary = pd.DataFrame(rows)
output = results / "ta_followup" / "machine4_sensor_ablation.csv"
summary.to_csv(output, index=False)
print(summary.round(4).to_string(index=False))