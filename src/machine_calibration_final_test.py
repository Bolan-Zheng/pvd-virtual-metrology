from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results/test/machine_holdout_predictions.csv"
MANIFEST = ROOT / "results/data_audit/split_manifest.csv"
OUTPUT = ROOT / "results/test/five_wafer_calibration"

CALIBRATION_WAFERS = 5
SCORE_LOTS = 10
DELAYS_H = (0.0, 2.0)
PRIMARY_DELAY_H = 0.0
TARGET = "wiwnu_pct"

METHODS = (
    "source_mean",
    "raw_rf",
    "local_mean",
    "corrected_rf",
)
MAE_COLUMNS = [f"{name}_mae" for name in METHODS]


def load_data():
    if not INPUT.is_file():
        raise FileNotFoundError(f"Missing prediction file: {INPUT}")

    data = pd.read_csv(
        INPUT, parse_dates=["runstart", "runend"]
    )

    required = [
        "wafer_id", "lot", "machine",
        "runstart", "runend", TARGET,
        "rf_without", "baseline_without",
    ]

    missing = set(required) - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if data[required].isna().any().any():
        raise ValueError("Required prediction fields contain missing values.")
    if data["wafer_id"].duplicated().any():
        raise ValueError("Duplicate prediction wafer IDs.")
    if data["runend"].lt(data["runstart"]).any():
        raise ValueError("Reversed processing intervals.")

    numeric = data[
        [TARGET, "rf_without", "baseline_without"]
    ].to_numpy()
    if not np.isfinite(numeric).all():
        raise ValueError("Nonfinite targets or predictions.")

    manifest = pd.read_csv(
        MANIFEST, parse_dates=["runstart", "runend"]
    )
    if manifest["wafer_id"].duplicated().any():
        raise ValueError("Duplicate wafer IDs in split manifest.")

    earlier = manifest.loc[
        manifest["split"].isin(["train", "validation"])
    ]
    test = manifest.loc[manifest["split"].eq("test")]

    if earlier.empty or test.empty:
        raise ValueError("Missing earlier or test-period records.")

    assert set(data["wafer_id"]) == set(test["wafer_id"])
    assert set(earlier["lot"]).isdisjoint(test["lot"])
    assert earlier["runend"].max() < test["runstart"].min()

    # Confirm prediction metadata agree with the split manifest.
    expected = test.set_index("wafer_id").loc[data["wafer_id"]]
    for column in ["machine", "lot", "runstart", "runend"]:
        assert np.array_equal(
            data[column].to_numpy(),
            expected[column].to_numpy(),
        ), f"Metadata mismatch: {column}"

    # Use only predictions excluding target-machine history.
    return data.rename(columns={
        "rf_without": "rf",
        "baseline_without": "source_mean",
    })


def select_score(pool, lots, excluded_lots, ready_time):
    eligible = lots.loc[
        ~lots.index.isin(excluded_lots)
        & lots["first_completion"].gt(ready_time)
    ].sort_values(
        ["first_completion", "first"], kind="stable"
    )

    chosen = eligible.head(SCORE_LOTS)
    if len(chosen) < SCORE_LOTS:
        return None

    score = pool.loc[pool["lot"].isin(chosen.index)].copy()

    assert score["runend"].gt(ready_time).all()
    assert set(score["lot"]).isdisjoint(excluded_lots)

    return score


def make_plans(machine, wafers):
    """Choose every window using IDs and timestamps, not prediction errors."""
    wafers = wafers.sort_values(
        ["runstart", "wafer_id"], kind="stable"
    ).copy()

    lots = (
        wafers.groupby("lot")
        .agg(
            first=("runstart", "min"),
            last=("runend", "max"),
            first_completion=("runend", "min"),
        )
        .sort_values(["first", "last"], kind="stable")
    )

    plans = []
    start = 0

    while start < len(lots):
        remaining = lots.iloc[start:]
        pool = wafers.loc[
            wafers["lot"].isin(remaining.index)
        ].copy()

        if len(pool) < CALIBRATION_WAFERS:
            break

        calibration = pool.head(CALIBRATION_WAFERS).copy()
        excluded = set(calibration["lot"])
        base_ready = calibration["runend"].max()
        origin = remaining["first"].iloc[0]

        ready = {
            delay: base_ready + pd.Timedelta(hours=delay)
            for delay in DELAYS_H
        }

        immediate = {
            delay: select_score(
                pool, remaining, excluded, ready[delay]
            )
            for delay in DELAYS_H
        }

        if any(score is None for score in immediate.values()):
            break

        common = select_score(
            pool, remaining, excluded, max(ready.values())
        )
        if common is None:
            break

        plans.append({
            "machine": machine,
            "window": len(plans) + 1,
            "origin": origin,
            "pool": pool,
            "calibration": calibration,
            "base_ready": base_ready,
            "ready": ready,
            "immediate": immediate,
            "common": common,
        })

        # All delay scenarios share the same next startup point.
        used_until = max(
            common["runend"].max(),
            *(s["runend"].max() for s in immediate.values()),
        )
        next_start = int(
            lots["first"].searchsorted(used_until, side="right")
        )
        assert next_start > start
        start = next_start

    return plans


def evaluate_plan(plan):
    calibration = plan["calibration"]

    local_mean = calibration[TARGET].mean()
    offset = (calibration[TARGET] - calibration["rf"]).mean()
    excluded = set(calibration["lot"])

    records = []

    for delay in DELAYS_H:
        ready = plan["ready"][delay]

        waiting = plan["pool"].loc[
            ~plan["pool"]["lot"].isin(excluded)
            & plan["pool"]["runend"].gt(plan["base_ready"])
            & plan["pool"]["runend"].le(ready)
        ]

        for mode, score in (
            ("immediate", plan["immediate"][delay]),
            ("common", plan["common"]),
        ):
            actual = score[TARGET].to_numpy()
            rf = score["rf"].to_numpy()

            predictions = {
                "source_mean": score["source_mean"].to_numpy(),
                "raw_rf": rf,
                "local_mean": np.full(len(score), local_mean),
                "corrected_rf": rf + offset,
            }

            metrics = {}
            for method, prediction in predictions.items():
                error = actual - prediction
                metrics[f"{method}_mae"] = np.abs(error).mean()
                metrics[f"{method}_rmse"] = np.sqrt(
                    np.square(error).mean()
                )

            records.append({
                "machine": plan["machine"],
                "window": plan["window"],
                "mode": mode,
                "delay_h": delay,
                "window_start": plan["origin"],
                "calibration_ready": ready,
                "calibration_wafers": len(calibration),
                "calibration_lots": calibration["lot"].nunique(),
                "startup_span_h": (
                    ready - plan["origin"]
                ).total_seconds() / 3600,
                "recorded_finishes_while_waiting": len(waiting),
                "score_wafers": len(score),
                "score_lots": score["lot"].nunique(),
                "local_mean_pct": local_mean,
                "offset_pp": offset,
                **metrics,
                "calibration_wafer_ids": "|".join(
                    calibration["wafer_id"].astype(str)
                ),
                "score_wafer_ids": "|".join(
                    score["wafer_id"].astype(str)
                ),
            })

    return records


def main():
    data = load_data()
    OUTPUT.mkdir(parents=True, exist_ok=True)

    # Record the frozen protocol before calculating calibration results.
    protocol = {
        "evaluation": "Later-period evaluation of a frozen calibration rule",
        "prior_use": (
            "This period was previously evaluated for the original models."
        ),
        "primary_method": "Mean of first five recorded target-machine wafers",
        "calibration_wafers": CALIBRATION_WAFERS,
        "score_lots": SCORE_LOTS,
        "delays_h": list(DELAYS_H),
        "primary_delay_h": PRIMARY_DELAY_H,
        "primary_scoring_mode": "immediate",
        "primary_metric": "MAE",
        "secondary_metric": "RMSE",
        "error_unit": "WIWNU percentage points",
        "rf_prediction_column": "rf_without",
        "baseline_column": "baseline_without",
        "aggregation": "Average windows within machine, then equal machine weights",
        "update_during_scoring": False,
        "input_file": str(INPUT.relative_to(ROOT)),
    }
    (OUTPUT / "frozen_protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )

    plans = []
    for machine, wafers in data.groupby("machine", sort=True):
        machine_plans = make_plans(machine, wafers)
        if not machine_plans:
            raise ValueError(
                f"{machine}: no complete window under the frozen protocol."
            )
        plans.extend(machine_plans)

    # Save the time-based window plan before calculating errors.
    plan_rows = []
    for plan in plans:
        plan_rows.append({
            "machine": plan["machine"],
            "window": plan["window"],
            "window_start": plan["origin"],
            "calibration_base_ready": plan["base_ready"],
            "calibration_wafer_ids": "|".join(
                plan["calibration"]["wafer_id"].astype(str)
            ),
            "common_score_wafer_ids": "|".join(
                plan["common"]["wafer_id"].astype(str)
            ),
        })
    pd.DataFrame(plan_rows).to_csv(
        OUTPUT / "fixed_test_windows.csv", index=False
    )

    results = pd.DataFrame([
        record
        for plan in plans
        for record in evaluate_plan(plan)
    ])

    common = results.loc[results["mode"].eq("common")]
    keys = ["machine", "window"]

    assert common.groupby(keys)[
        "score_wafer_ids"
    ].nunique().eq(1).all()

    spread = (
        common.groupby(keys)[MAE_COLUMNS].max()
        - common.groupby(keys)[MAE_COLUMNS].min()
    ).abs()
    assert spread.to_numpy().max() < 1e-12

    fields = [
        "calibration_wafers",
        "calibration_lots",
        "startup_span_h",
        "recorded_finishes_while_waiting",
        "score_wafers",
        *[
            f"{method}_{metric}"
            for method in METHODS
            for metric in ("mae", "rmse")
        ],
    ]

    by_machine = results.groupby(
        ["machine", "mode", "delay_h"]
    )[fields].mean()

    summary = by_machine.groupby(
        level=["mode", "delay_h"]
    ).mean()

    primary = results.loc[
        results["mode"].eq("immediate")
        & results["delay_h"].eq(PRIMARY_DELAY_H)
    ]

    counts = primary.groupby("machine").agg(
        startup_windows=("window", "size"),
        calibration_wafers_total=("calibration_wafers", "sum"),
        score_wafers_total=("score_wafers", "sum"),
    )

    print("FROZEN LATER-PERIOD EVALUATION")
    print(
        f"Input: {len(data)} wafers, "
        f"{data['machine'].nunique()} machines"
    )
    print(
        f"Period: {data['runstart'].min()} "
        f"to {data['runend'].max()}"
    )
    print("\nPrimary: first 5 wafers, local mean, 0-hour delay.")
    print("Score the next 10 eligible complete lots per window.")
    print("\nWindow counts")
    print(counts.to_string())

    primary_summary = summary.loc[
        ("immediate", PRIMARY_DELAY_H)
    ]
    print("\nPRIMARY RESULTS")
    print("MAE and RMSE: WIWNU percentage points")
    print(pd.DataFrame({
        "MAE": {
            method: primary_summary[f"{method}_mae"]
            for method in METHODS
        },
        "RMSE": {
            method: primary_summary[f"{method}_rmse"]
            for method in METHODS
        },
    }).round(4).to_string())

    print("\nPRIMARY RESULTS BY MACHINE")
    print(
        by_machine.xs(
            ("immediate", PRIMARY_DELAY_H),
            level=["mode", "delay_h"],
        )[MAE_COLUMNS].round(4).to_string()
    )

    print("\nSTARTUP AND WAITING")
    print(
        summary.xs("common", level="mode")[[
            "calibration_wafers",
            "calibration_lots",
            "startup_span_h",
            "recorded_finishes_while_waiting",
        ]].round(4).to_string()
    )

    for mode in ("immediate", "common"):
        print(f"\n{mode.upper()} DELAY COMPARISON")
        print(
            summary.xs(mode, level="mode")[[
                "score_wafers", *MAE_COLUMNS
            ]].round(4).to_string()
        )

    print("\nPairing check passed: COMMON errors match across delays.")

    results.to_csv(OUTPUT / "test_window_results.csv", index=False)
    by_machine.to_csv(OUTPUT / "test_by_machine.csv")
    summary.to_csv(OUTPUT / "test_summary.csv")
    counts.to_csv(OUTPUT / "test_window_counts.csv")

    print(f"\nSaved results: {OUTPUT}")


if __name__ == "__main__":
    main()