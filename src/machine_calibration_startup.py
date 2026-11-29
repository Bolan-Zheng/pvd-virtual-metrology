from pathlib import Path
import argparse

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT = (
    ROOT
    / "results/validation/machine_transfer_calibration"
    / "zero_shot_predictions.csv"
)
TARGET = "wiwnu_pct"

METHODS = (
    "source_mean_mae",
    "raw_rf_mae",
    "local_mean_mae",
    "corrected_rf_mae",
)


def select_score(pool, lots, excluded_lots, ready_time, score_lots):
    """Select complete lots whose recorded wafers all finish after startup."""
    eligible = lots.loc[
        ~lots.index.isin(excluded_lots)
        & lots["first_completion"].gt(ready_time)
    ].sort_values(
        ["first_completion", "first"],
        kind="stable",
    )

    selected = eligible.head(score_lots)

    if len(selected) < score_lots:
        return None

    score = pool.loc[pool["lot"].isin(selected.index)].copy()

    assert score["runend"].gt(ready_time).all()
    assert set(score["lot"]).isdisjoint(excluded_lots)

    return score


def make_record(machine, window, mode, policy,
                calibration, score, startup, ready_time):
    local_mean = calibration[TARGET].mean()
    offset = (calibration[TARGET] - calibration["rf"]).mean()

    actual = score[TARGET].to_numpy()
    rf = score["rf"].to_numpy()

    predictions = {
        "source_mean_mae": score["source_mean"].to_numpy(),
        "raw_rf_mae": rf,
        "local_mean_mae": np.full(len(score), local_mean),
        "corrected_rf_mae": rf + offset,
    }

    return {
        "machine": machine,
        "window": window,
        "mode": mode,
        "policy": policy,
        "startup": startup,
        "calibration_ready": ready_time,
        "assumed_startup_h": (
            ready_time - startup
        ).total_seconds() / 3600,
        "calibration_wafers": len(calibration),
        "calibration_lots": calibration["lot"].nunique(),
        "score_wafers": len(score),
        "score_lots": score["lot"].nunique(),
        "local_mean_pct": local_mean,
        "offset_pp": offset,
        **{
            name: np.abs(actual - prediction).mean()
            for name, prediction in predictions.items()
        },
        "calibration_wafer_ids": "|".join(
            calibration["wafer_id"].astype(str)
        ),
        "score_wafer_ids": "|".join(
            score["wafer_id"].astype(str)
        ),
    }


def evaluate_machine(machine, wafers, delay, score_lots):
    wafers = wafers.sort_values(
        ["runstart", "wafer_id"], kind="stable"
    ).copy()

    all_lots = (
        wafers.groupby("lot")
        .agg(
            first=("runstart", "min"),
            last=("runend", "max"),
            first_completion=("runend", "min"),
        )
        .sort_values(["first", "last"], kind="stable")
    )

    records = []
    start = 0
    window = 0

    while start < len(all_lots):
        remaining_lots = all_lots.iloc[start:]
        pool = wafers.loc[
            wafers["lot"].isin(remaining_lots.index)
        ].copy()

        if len(remaining_lots) < 3 or len(pool) < 5:
            break

        startup = remaining_lots["first"].iloc[0]

        # First recorded wafers by processing start time.
        calibrations = {
            "first_5_wafers": pool.head(5).copy(),
            "first_3_lots": pool.loc[
                pool["lot"].isin(remaining_lots.index[:3])
            ].copy(),
        }

        ready = {
            policy: calibration["runend"].max() + delay
            for policy, calibration in calibrations.items()
        }

        # Each policy starts scoring as soon as its calibration is ready.
        immediate = {
            policy: select_score(
                pool,
                remaining_lots,
                set(calibration["lot"]),
                ready[policy],
                score_lots,
            )
            for policy, calibration in calibrations.items()
        }

        # Fair accuracy comparison on identical future wafers.
        common_ready = max(ready.values())
        excluded_union = set().union(
            *(set(c["lot"]) for c in calibrations.values())
        )

        common = select_score(
            pool,
            remaining_lots,
            excluded_union,
            common_ready,
            score_lots,
        )

        # Retain only windows supporting both policies and both comparisons.
        if common is None or any(
            score is None for score in immediate.values()
        ):
            break

        window += 1

        for policy, calibration in calibrations.items():
            for mode, score in (
                ("immediate", immediate[policy]),
                ("common", common),
            ):
                records.append(
                    make_record(
                        machine,
                        window,
                        mode,
                        policy,
                        calibration,
                        score,
                        startup,
                        ready[policy],
                    )
                )

        # Next startup window begins after all scored lots have finished.
        used_until = max(
            common["runend"].max(),
            *(score["runend"].max() for score in immediate.values()),
        )

        next_start = int(
            all_lots["first"].searchsorted(
                used_until, side="right"
            )
        )
        assert next_start > start
        start = next_start

    return records


def main():
    parser = argparse.ArgumentParser(
        description="Compare 5-wafer and 3-lot startup calibration."
    )
    parser.add_argument(
        "--delay-hours",
        type=float,
        default=0.0,
        help="Assumed metrology delay after processing completion.",
    )
    parser.add_argument(
        "--score-lots",
        type=int,
        default=10,
        help="Number of future lots scored per startup window.",
    )
    args = parser.parse_args()

    if not np.isfinite(args.delay_hours) or args.delay_hours < 0:
        parser.error("--delay-hours must be finite and nonnegative.")
    if args.score_lots < 1:
        parser.error("--score-lots must be at least 1.")

    if not INPUT.is_file():
        raise SystemExit(
            f"Missing input: {INPUT}\n"
            "Run machine_transfer_calibration.py --stage zero-shot first."
        )

    data = pd.read_csv(
        INPUT,
        parse_dates=["runstart", "runend"],
    )

    required = [
        "machine", "wafer_id", "lot",
        "runstart", "runend",
        TARGET, "source_mean", "rf",
    ]

    missing = set(required) - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if data[required].isna().any().any():
        raise ValueError("Required fields contain missing values.")
    if data["wafer_id"].duplicated().any():
        raise ValueError("Duplicate wafer IDs found.")
    if data["runend"].lt(data["runstart"]).any():
        raise ValueError("Some processing intervals are reversed.")
    if not np.isfinite(
        data[[TARGET, "source_mean", "rf"]].to_numpy()
    ).all():
        raise ValueError("Targets or predictions contain nonfinite values.")

    delay = pd.Timedelta(hours=args.delay_hours)
    records = []

    for machine, wafers in data.groupby("machine", sort=True):
        machine_records = evaluate_machine(
            machine, wafers, delay, args.score_lots
        )
        if not machine_records:
            raise ValueError(
                f"{machine}: no complete paired startup window. "
                "Try reducing --score-lots."
            )
        records.extend(machine_records)

    windows = pd.DataFrame(records)

    # Average windows within each machine, then weight machines equally.
    fields = [
        "calibration_wafers",
        "calibration_lots",
        "assumed_startup_h",
        "score_wafers",
        *METHODS,
    ]

    by_machine = windows.groupby(
        ["machine", "mode", "policy"]
    )[fields].mean()

    summary = by_machine.groupby(
        level=["mode", "policy"]
    ).mean()

    counts = (
        windows.loc[
            windows["mode"].eq("common")
            & windows["policy"].eq("first_5_wafers")
        ]
        .groupby("machine")
        .agg(
            startup_windows=("window", "size"),
            common_score_wafers=("score_wafers", "sum"),
        )
    )

    print(
        f"Assumed metrology delay: {args.delay_hours:g} hours"
    )
    print(f"Future lots per scoring block: {args.score_lots}")
    print("\nPaired, non-overlapping startup windows")
    print(counts.to_string())

    for mode in ("immediate", "common"):
        print(f"\n{mode.upper()} comparison")
        print("MAE unit: WIWNU percentage points")
        print(
            summary.xs(mode, level="mode")
            .round(4)
            .to_string()
        )

    print("\nCOMMON comparison by machine")
    print(
        by_machine.xs("common", level="mode")[
            ["calibration_wafers", *METHODS]
        ].round(4).to_string()
    )

    output = (
        ROOT
        / "results/validation/machine_transfer_calibration"
        / (
            f"startup_delay_{args.delay_hours:g}h"
            f"_score_{args.score_lots}lots"
        )
    )
    output.mkdir(parents=True, exist_ok=True)

    windows.to_csv(output / "startup_windows.csv", index=False)
    by_machine.to_csv(output / "startup_by_machine.csv")
    summary.to_csv(output / "startup_summary.csv")
    counts.to_csv(output / "startup_counts.csv")

    print(f"\nSaved results: {output}")
    print(
        "Startup hours use an assumed metrology delay; "
        "they are not observed laboratory turnaround times."
    )


if __name__ == "__main__":
    main()