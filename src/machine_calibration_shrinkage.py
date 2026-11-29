from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

VALIDATION_WINDOWS = (
    ROOT / "results/validation/machine_transfer_calibration"
    / "paired_delay/paired_window_results.csv"
)
VALIDATION_PREDICTIONS = (
    ROOT / "results/validation/machine_transfer_calibration"
    / "zero_shot_predictions.csv"
)

TEST_WINDOWS = (
    ROOT / "results/test/five_wafer_calibration"
    / "test_window_results.csv"
)
TEST_PREDICTIONS = (
    ROOT / "results/test/machine_holdout_predictions.csv"
)

OUTPUT = ROOT / "results/calibration_shrinkage"

WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
Y = "wiwnu_pct"
EPS = 1e-12

MODEL_ORDER = [
    "source_mean",
    "raw_rf",
    "local_full",
    "local_selected",
    "rf_full_offset",
    "rf_selected_offset",
]


def print_table(frame, index=True):
    print(frame.to_string(
        index=index,
        float_format=lambda value: f"{value:.4f}",
    ))


def split_ids(value):
    ids = str(value).split("|")
    if not ids or any(not item for item in ids):
        raise ValueError("Invalid wafer ID list.")
    if len(ids) != len(set(ids)):
        raise ValueError("Repeated wafer IDs.")
    return ids


def load_parts(window_path, prediction_path, test=False):
    for path in (window_path, prediction_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    windows = pd.read_csv(window_path)

    selected = (
        windows["mode"].eq("immediate")
        & windows["delay_h"].eq(0)
    )
    if "policy" in windows.columns:
        selected &= windows["policy"].eq("first_5_wafers")

    windows = windows.loc[selected].copy()

    if windows.empty:
        raise ValueError(f"No primary windows in {window_path}")
    if windows.duplicated(["machine", "window"]).any():
        raise ValueError("Duplicate primary windows.")

    predictions = pd.read_csv(
        prediction_path,
        parse_dates=["runstart", "runend"],
    )

    if test:
        predictions = predictions.rename(columns={
            "rf_without": "rf",
            "baseline_without": "source_mean",
        })

    required = [
        "wafer_id", "lot", "machine",
        "runstart", "runend", Y, "rf", "source_mean",
    ]
    if predictions[required].isna().any().any():
        raise ValueError("Missing prediction fields.")
    if predictions["wafer_id"].duplicated().any():
        raise ValueError("Duplicate prediction wafer IDs.")
    if not np.isfinite(
        predictions[[Y, "rf", "source_mean"]].to_numpy()
    ).all():
        raise ValueError("Nonfinite targets or predictions.")

    lookup = predictions.set_index("wafer_id", drop=False)
    parts = []

    for _, row in windows.iterrows():
        cal_ids = split_ids(row["calibration_wafer_ids"])
        score_ids = split_ids(row["score_wafer_ids"])

        calibration = lookup.loc[cal_ids]
        score = lookup.loc[score_ids]

        assert len(calibration) == 5
        assert score["lot"].nunique() == 10
        assert set(cal_ids).isdisjoint(score_ids)
        assert set(calibration["lot"]).isdisjoint(score["lot"])
        assert calibration["machine"].eq(row["machine"]).all()
        assert score["machine"].eq(row["machine"]).all()

        ready = pd.Timestamp(row["calibration_ready"])
        assert calibration["runend"].max() <= ready
        assert score["runend"].gt(ready).all()

        actual = score[Y].to_numpy()
        rf = score["rf"].to_numpy()
        source = score["source_mean"].to_numpy()

        local_mean = calibration[Y].mean()
        offset = (
            calibration[Y] - calibration["rf"]
        ).mean()

        # Confirm the reconstructed cases match the original evaluation.
        references = {
            "source_mean_mae": np.abs(actual - source).mean(),
            "raw_rf_mae": np.abs(actual - rf).mean(),
            "local_mean_mae": np.abs(actual - local_mean).mean(),
            "corrected_rf_mae": np.abs(
                actual - (rf + offset)
            ).mean(),
        }
        for column, value in references.items():
            assert np.isclose(
                value, row[column], rtol=0, atol=1e-10
            ), (row["machine"], row["window"], column)

        parts.append({
            "machine": row["machine"],
            "window": row["window"],
            "actual": actual,
            "rf": rf,
            "source": source,
            "local_mean": local_mean,
            "offset": offset,
            "score_wafers": len(score),
            "source_mae": references["source_mean_mae"],
            "rf_mae": references["raw_rf_mae"],
        })

    return parts


def make_record(part, model, weight, predicted):
    errors = part["actual"] - predicted
    mae = np.abs(errors).mean()

    gain_source = part["source_mae"] - mae
    gain_rf = part["rf_mae"] - mae

    return {
        "machine": part["machine"],
        "window": part["window"],
        "model": model,
        "weight": weight,
        "score_wafers": part["score_wafers"],
        "mae": mae,
        "rmse": np.sqrt(np.square(errors).mean()),
        "mean_actual_minus_predicted": errors.mean(),
        "gain_vs_source_pp": gain_source,
        "gain_vs_rf_pp": gain_rf,
        "win_vs_source_pct": 100 * (gain_source > EPS),
        "win_vs_rf_pct": 100 * (gain_rf > EPS),
        "loss_vs_source_pp": max(0.0, -gain_source),
        "loss_vs_rf_pp": max(0.0, -gain_rf),
    }


def summarize(records):
    fields = [
        "mae", "rmse",
        "gain_vs_source_pp", "gain_vs_rf_pp",
        "win_vs_source_pct", "win_vs_rf_pct",
    ]

    # Same aggregation as the existing evaluation:
    # windows within machine, then equal machine weights.
    by_machine = records.groupby(
        ["machine", "model", "weight"],
        dropna=False,
    )[fields].mean()

    overall = by_machine.groupby(
        level=["model", "weight"],
        dropna=False,
    ).mean()

    worst = records.groupby(
        ["model", "weight"], dropna=False
    )[["loss_vs_source_pp", "loss_vs_rf_pp"]].max()

    overall = overall.join(worst.rename(columns={
        "loss_vs_source_pp": "worst_loss_vs_source_pp",
        "loss_vs_rf_pp": "worst_loss_vs_rf_pp",
    }))

    return by_machine, overall


def choose_weight(summary, family):
    table = summary.xs(family, level="model")
    best_mae = table["mae"].min()

    # If numerically tied, choose the smaller calibration weight.
    candidates = table.index[
        table["mae"].le(best_mae + EPS)
    ]
    return float(min(candidates))


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    validation = load_parts(
        VALIDATION_WINDOWS,
        VALIDATION_PREDICTIONS,
    )

    validation_records = []

    for part in validation:
        for weight in WEIGHTS:
            local_prediction = (
                (1 - weight) * part["source"]
                + weight * part["local_mean"]
            )
            rf_prediction = (
                part["rf"] + weight * part["offset"]
            )

            validation_records.extend([
                make_record(
                    part, "local", weight, local_prediction
                ),
                make_record(
                    part, "rf_offset", weight, rf_prediction
                ),
            ])

    validation_records = pd.DataFrame(validation_records)
    validation_by_machine, validation_summary = summarize(
        validation_records
    )

    local_weight = choose_weight(
        validation_summary, "local"
    )
    rf_weight = choose_weight(
        validation_summary, "rf_offset"
    )

    print("VALIDATION WEIGHT COMPARISON")
    print("Primary selection metric: equal-machine mean MAE.")
    print_table(validation_summary[[
        "mae", "rmse",
        "win_vs_source_pct", "win_vs_rf_pct",
        "worst_loss_vs_source_pp", "worst_loss_vs_rf_pp",
    ]])

    print("\nWEIGHTS SELECTED ON VALIDATION ONLY")
    print(f"Local-mean weight: {local_weight:g}")
    print(f"RF-offset weight: {rf_weight:g}")

    # Save the selected settings before evaluating the later period.
    protocol = {
        "calibration_wafers": 5,
        "scoring_mode": "immediate",
        "delay_hours": 0,
        "score_lots": 10,
        "weight_grid": list(WEIGHTS),
        "selection_metric": (
            "Mean window MAE within machine, then equal machine weights"
        ),
        "selected_local_weight": local_weight,
        "selected_rf_offset_weight": rf_weight,
        "later_period_status": (
            "Exploratory follow-up: this test period has already been inspected."
        ),
    }
    (OUTPUT / "validation_selected_weights.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )

    # Evaluate only the validation-selected weights and fixed references.
    test = load_parts(
        TEST_WINDOWS,
        TEST_PREDICTIONS,
        test=True,
    )

    test_records = []

    for part in test:
        predictions = {
            "source_mean": (
                np.nan,
                part["source"],
            ),
            "raw_rf": (
                np.nan,
                part["rf"],
            ),
            "local_full": (
                1.0,
                np.full(
                    len(part["actual"]), part["local_mean"]
                ),
            ),
            "local_selected": (
                local_weight,
                (1 - local_weight) * part["source"]
                + local_weight * part["local_mean"],
            ),
            "rf_full_offset": (
                1.0,
                part["rf"] + part["offset"],
            ),
            "rf_selected_offset": (
                rf_weight,
                part["rf"] + rf_weight * part["offset"],
            ),
        }

        for model, (weight, predicted) in predictions.items():
            test_records.append(
                make_record(part, model, weight, predicted)
            )

    test_records = pd.DataFrame(test_records)
    test_by_machine, test_summary = summarize(test_records)

    # Display methods in a consistent order.
    display = test_summary.reset_index().set_index("model")
    display = display.reindex(MODEL_ORDER)

    print("\nLATER-PERIOD EXPLORATORY RESULTS")
    print("MAE, RMSE and losses: WIWNU percentage points.")
    print_table(display[[
        "weight",
        "mae", "rmse",
        "win_vs_source_pct", "win_vs_rf_pct",
        "worst_loss_vs_source_pp", "worst_loss_vs_rf_pp",
    ]])

    print("\nLATER-PERIOD MAE BY MACHINE")
    machine_mae = test_records.groupby(
        ["machine", "model"]
    )["mae"].mean().unstack("model")
    print_table(machine_mae.reindex(columns=MODEL_ORDER))

    print("\nPREVIOUS FAILURE CASES: WINDOW MAE")
    cases = pd.MultiIndex.from_tuples([
        ("machine_6", 9),
        ("machine_5", 1),
        ("machine_3", 3),
    ], names=["machine", "window"])

    case_mae = test_records.pivot(
        index=["machine", "window"],
        columns="model",
        values="mae",
    )
    print_table(
        case_mae.reindex(
            index=cases, columns=MODEL_ORDER
        )
    )

    validation_records.to_csv(
        OUTPUT / "validation_window_results.csv",
        index=False,
    )
    validation_by_machine.to_csv(
        OUTPUT / "validation_by_machine.csv"
    )
    validation_summary.to_csv(
        OUTPUT / "validation_weight_summary.csv"
    )
    test_records.to_csv(
        OUTPUT / "test_exploratory_window_results.csv",
        index=False,
    )
    test_by_machine.to_csv(
        OUTPUT / "test_exploratory_by_machine.csv"
    )
    test_summary.to_csv(
        OUTPUT / "test_exploratory_summary.csv"
    )

    print(f"\nSaved results: {OUTPUT}")
    print(
        "A selected weight of 0 or 1 is allowed. "
        "The script does not force shrinkage to improve performance."
    )


if __name__ == "__main__":
    main()