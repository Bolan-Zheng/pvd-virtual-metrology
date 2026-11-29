"""Evaluate zero-shot offsets and few-shot calibration on held-out PVD machines."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

Y = "wiwnu_pct"
CUTOFF = pd.Timestamp("2023-07-01")
THICKNESS = [f"RAW_VALUE_t_{i}" for i in range(1, 18)]
SIMILARITY_INPUTS = [
    "VOLTS_TARGET_DEP1_A",
    "POWER_TARGET_DEP1_A",
    "POWER_TARGET_SPS_DEP1_A",
    "AMPS_TARGET_20_90_DELTA_DEP1",
    "T_DEP1_PROCESS",
]
BUDGETS = (0, 1, 3, 5, 10)


def load_data(root, candidates):
    manifest = pd.read_csv(
        root / "results/data_audit/split_manifest.csv",
        parse_dates=["runstart", "runend"],
    )
    manifest = manifest.loc[manifest["split"].isin(["train", "validation"])]
    raw = pd.read_csv(
        root / "data/raw/apc_spc_AlCu_inputs_outputs.csv",
        sep=";",
        skiprows=1,
        usecols=["wafer_id", *dict.fromkeys(candidates + SIMILARITY_INPUTS + THICKNESS)],
    )
    data = manifest.merge(raw, on="wafer_id", how="left", validate="one_to_one")
    thickness = data[THICKNESS]
    valid = np.isfinite(thickness).all(axis=1) & thickness.gt(0).all(axis=1)
    if not valid.all():
        raise ValueError("Selected rows contain missing or invalid thickness readings.")
    data = data.copy()
    data[Y] = 100 * thickness.std(axis=1, ddof=0) / thickness.mean(axis=1)
    return data


def fit_rf(rows, plan):
    transfer = plan["transfer"]
    inputs = rows[transfer["candidate_features"]]
    keep = inputs.notna().mean().ge(transfer["minimum_observed_fraction"])
    if transfer["require_nonconstant_source_feature"]:
        keep &= inputs.nunique().gt(1)
    features = inputs.columns[keep]
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        RandomForestRegressor(**plan["rf_parameters"]),
    )
    model.fit(rows[features], rows[Y])
    return model, features


def split_training_lots(train):
    lots = train.groupby("lot").agg(first=("runstart", "min"), last=("runend", "max"))
    early = train.loc[train["lot"].isin(lots.index[lots["last"] < CUTOFF])]
    late = train.loc[train["lot"].isin(lots.index[lots["first"] >= CUTOFF])]
    return early, late


def similarity_weights(early_source, late, target, peers):
    early_inputs = early_source[SIMILARITY_INPUTS]
    median = early_inputs.median()
    scale = (early_inputs.quantile(0.75) - early_inputs.quantile(0.25)).where(
        lambda values: values.gt(0), 1.0
    )
    target_scaled = (target[SIMILARITY_INPUTS].fillna(median) - median) / scale
    distances = {}
    for peer in peers:
        peer_inputs = late.loc[late["machine"].eq(peer), SIMILARITY_INPUTS]
        peer_scaled = (peer_inputs.fillna(median) - median) / scale
        knn = NearestNeighbors(n_neighbors=5).fit(peer_scaled)
        distances[peer] = knn.kneighbors(target_scaled, return_distance=True)[0].mean(
            axis=1
        ) / np.sqrt(len(SIMILARITY_INPUTS))
    distances = pd.DataFrame(distances, index=target.index)
    weights = 1 / (distances + 0.05)
    return weights.div(weights.sum(axis=1), axis=0)


def evaluate_zero_shot(data, plan):
    train = data.loc[data["split"].eq("train")]
    validation = data.loc[data["split"].eq("validation")]
    assert set(train["lot"]).isdisjoint(validation["lot"])
    assert train["runend"].max() < validation["runstart"].min()
    early, late = split_training_lots(train)
    machines = sorted(validation["machine"].unique())

    # Excluding {target, peer} gives the same early RF in both directions.
    # Keep only predictions from these fits, rather than storing all the trees.
    residuals = {}
    for machine_a, machine_b in combinations(machines, 2):
        train_rows = early.loc[~early["machine"].isin([machine_a, machine_b])]
        model, features = fit_rf(train_rows, plan)
        for target, peer in ((machine_a, machine_b), (machine_b, machine_a)):
            rows = late.loc[late["machine"].eq(peer)]
            if len(rows) < 5:
                raise ValueError(f"{peer} needs at least five late training wafers.")
            residuals[target, peer] = rows[Y].to_numpy() - model.predict(rows[features])
        print(f"Fitted calibration pair {machine_a}, {machine_b}", flush=True)

    parts = []
    for target in machines:
        peers = [machine for machine in machines if machine != target]
        source = train.loc[train["machine"].isin(peers)]
        rows = validation.loc[validation["machine"].eq(target)]
        model, features = fit_rf(source, plan)
        base = model.predict(rows[features])
        early_source = early.loc[early["machine"].isin(peers)]
        weights = similarity_weights(early_source, late, rows, peers)
        peer_offsets = pd.Series({
            peer: residuals[target, peer].mean() for peer in peers
        })
        fixed_offset = np.concatenate([residuals[target, peer] for peer in peers]).mean()
        learned_offset = weights @ peer_offsets
        part = rows[["machine", "wafer_id", "lot", "runstart", "runend", Y]].assign(
            source_mean=source[Y].mean(),
            rf=base,
            fixed_offset=fixed_offset,
            similarity_offset=learned_offset,
            rf_fixed=base + fixed_offset,
            rf_similarity=base + learned_offset,
        )
        parts.append(part)
        print(f"Scored {target}: {len(rows)} validation wafers", flush=True)
    return pd.concat(parts, ignore_index=True)


def metrics(actual, prediction):
    error = actual - prediction
    return {
        "mae": np.abs(error).mean(),
        "rmse": np.sqrt(np.square(error).mean()),
        "bias_actual_minus_pred": error.mean(),
    }


def summarize_zero_shot(predictions):
    results = []
    for machine, rows in predictions.groupby("machine"):
        results.append({
            "machine": machine,
            "score_wafers": len(rows),
            "fixed_offset_pp": rows["fixed_offset"].mean(),
            "mean_similarity_offset_pp": rows["similarity_offset"].mean(),
        } | {
            f"{method}_{name}": value
            for method in ("source_mean", "rf", "rf_fixed", "rf_similarity")
            for name, value in metrics(rows[Y], rows[method]).items()
        })
    return pd.DataFrame(results)


def evaluate_few_shot(predictions):
    results = []
    for machine, rows in predictions.groupby("machine"):
        lots = rows.groupby("lot").agg(first=("runstart", "min"), last=("runend", "max"))
        lots = lots.sort_values(["first", "last"], kind="stable")
        calibration_window = lots.iloc[:max(BUDGETS)]
        later_lots = lots.index[lots["first"] > calibration_window["last"].max()]
        score = rows.loc[rows["lot"].isin(later_lots)]
        if len(calibration_window) < max(BUDGETS) or score.empty:
            raise ValueError(f"{machine} lacks calibration or later evaluation lots.")
        for budget in BUDGETS:
            calibration = rows.loc[rows["lot"].isin(calibration_window.index[:budget])]
            offset = (calibration[Y] - calibration["rf"]).mean() if budget else 0.0
            local_mean = calibration[Y].mean()
            result = {
                "machine": machine,
                "calibration_lots": budget,
                "calibration_wafers": len(calibration),
                "score_lots": score["lot"].nunique(),
                "score_wafers": len(score),
                "offset_pp": offset,
            }
            predictions_by_method = {
                "source_mean": score["source_mean"],
                "rf_local_offset": score["rf"] + offset,
                "local_mean": local_mean,
            }
            for method, prediction in predictions_by_method.items():
                for name, value in metrics(score[Y], prediction).items():
                    result[f"{method}_{name}"] = value
            results.append(result)
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--stage", choices=("all", "zero-shot", "few-shot"), default="all")
    args = parser.parse_args()
    root = args.project_dir
    output = args.output_dir or root / "results/validation/machine_transfer_calibration"
    output.mkdir(parents=True, exist_ok=True)
    predictions_path = output / "zero_shot_predictions.csv"

    if args.stage in ("all", "zero-shot"):
        plan = json.loads(
            (root / "results/protocol/final_evaluation_plan.json").read_text(encoding="utf-8")
        )
        data = load_data(root, plan["transfer"]["candidate_features"])
        predictions = evaluate_zero_shot(data, plan)
        predictions.to_csv(predictions_path, index=False)
        zero = summarize_zero_shot(predictions)
        zero.to_csv(output / "zero_shot_metrics.csv", index=False)
        print("\nZero shot (WIWNU percentage points)", flush=True)
        print(zero[[
            "machine", "score_wafers", "source_mean_mae", "rf_mae", "rf_fixed_mae",
            "rf_similarity_mae", "fixed_offset_pp", "mean_similarity_offset_pp",
        ]].round(4).to_string(index=False), flush=True)
    else:
        predictions = pd.read_csv(predictions_path, parse_dates=["runstart", "runend"])

    if args.stage in ("all", "few-shot"):
        few = evaluate_few_shot(predictions)
        few.to_csv(output / "few_shot_metrics.csv", index=False)
        print("\nMachine 5 few shot (WIWNU percentage points)")
        print(few.loc[few["machine"].eq("machine_5"), [
            "calibration_lots", "calibration_wafers", "score_wafers", "offset_pp",
            "source_mean_mae", "rf_local_offset_mae", "local_mean_mae",
        ]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()