from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT = (
    ROOT
    / "results/validation/machine_transfer_calibration"
    / "zero_shot_predictions.csv"
)
OUTPUT = (
    ROOT
    / "results/validation/machine_transfer_calibration"
    / "paired_delay"
)

DELAYS_H = (0.0, 2.0)
SCORE_LOTS = 10
TARGET = "wiwnu_pct"

ERROR_COLUMNS = [
    "source_mean_mae",
    "raw_rf_mae",
    "local_mean_mae",
    "corrected_rf_mae",
]


def select_score(pool, lots, excluded, ready_time):
    """Score complete lots finishing strictly after calibration is ready."""
    eligible = lots.loc[
        ~lots.index.isin(excluded)
        & lots["first_completion"].gt(ready_time)
    ].sort_values(
        ["first_completion", "first"],
        kind="stable",
    )

    selected = eligible.head(SCORE_LOTS)

    if len(selected) < SCORE_LOTS:
        return None

    score = pool.loc[pool["lot"].isin(selected.index)].copy()

    assert score["runend"].gt(ready_time).all()
    assert set(score["lot"]).isdisjoint(excluded)

    return score


def calculate_errors(calibration, score):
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
        name: np.abs(actual - predicted).mean()
        for name, predicted in predictions.items()
    }


def evaluate_machine(machine, wafers):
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
    manifest = []
    start = 0
    window = 0

    while start < len(all_lots):
        remaining = all_lots.iloc[start:]
        pool = wafers.loc[
            wafers["lot"].isin(remaining.index)
        ].copy()

        if len(remaining) < 3 or len(pool) < 5:
            break

        origin = remaining["first"].iloc[0]

        # These calibration samples are fixed across ALL delays.
        calibrations = {
            "first_5_wafers": pool.head(5).copy(),
            "first_3_lots": pool.loc[
                pool["lot"].isin(remaining.index[:3])
            ].copy(),
        }

        base_ready = {
            policy: calibration["runend"].max()
            for policy, calibration in calibrations.items()
        }

        immediate = {}
        ready_times = {}
        complete_window = True

        for policy, calibration in calibrations.items():
            excluded = set(calibration["lot"])

            for delay_h in DELAYS_H:
                key = (policy, delay_h)
                ready = (
                    base_ready[policy]
                    + pd.Timedelta(hours=delay_h)
                )
                ready_times[key] = ready

                score = select_score(
                    pool, remaining, excluded, ready
                )
                if score is None:
                    complete_window = False
                    break

                immediate[key] = score

            if not complete_window:
                break

        if not complete_window:
            break

        # One common scoring set for every policy AND every delay.
        excluded_union = set().union(
            *(set(c["lot"]) for c in calibrations.values())
        )
        common_ready = max(ready_times.values())

        common = select_score(
            pool, remaining, excluded_union, common_ready
        )
        if common is None:
            break

        window += 1

        manifest_row = {
            "machine": machine,
            "window": window,
            "window_start": origin,
            "common_ready": common_ready,
            "common_score_lot_ids": "|".join(
                common["lot"].drop_duplicates().astype(str)
            ),
        }

        for policy, calibration in calibrations.items():
            manifest_row[f"{policy}_calibration_ids"] = "|".join(
                calibration["wafer_id"].astype(str)
            )

            calibration_lots = set(calibration["lot"])
            calibration_ids = "|".join(
                calibration["wafer_id"].astype(str)
            )

            for delay_h in DELAYS_H:
                ready = ready_times[(policy, delay_h)]

                # Recorded, non-calibration-lot wafers finishing while
                # we wait for the calibration measurements to return.
                waiting = pool.loc[
                    ~pool["lot"].isin(calibration_lots)
                    & pool["runend"].gt(base_ready[policy])
                    & pool["runend"].le(ready)
                ]

                for mode, score in (
                    ("immediate", immediate[(policy, delay_h)]),
                    ("common", common),
                ):
                    records.append({
                        "machine": machine,
                        "window": window,
                        "policy": policy,
                        "delay_h": delay_h,
                        "mode": mode,
                        "window_start": origin,
                        "calibration_ready": ready,
                        "calibration_wafers": len(calibration),
                        "calibration_lots": len(calibration_lots),
                        "startup_span_h": (
                            ready - origin
                        ).total_seconds() / 3600,
                        "recorded_finishes_while_waiting": len(waiting),
                        "recorded_lots_while_waiting": (
                            waiting["lot"].nunique()
                        ),
                        "score_wafers": len(score),
                        "score_lots": score["lot"].nunique(),
                        **calculate_errors(calibration, score),
                        "calibration_wafer_ids": calibration_ids,
                        "score_wafer_ids": "|".join(
                            score["wafer_id"].astype(str)
                        ),
                    })

        # Generate the NEXT anchor once, using the latest scoring
        # finish across all policies and delays. All scenarios share it.
        used_until = max(
            common["runend"].max(),
            *(s["runend"].max() for s in immediate.values()),
        )
        manifest_row["window_used_until"] = used_until
        manifest.append(manifest_row)

        next_start = int(
            all_lots["first"].searchsorted(
                used_until, side="right"
            )
        )
        assert next_start > start
        start = next_start

    return records, manifest


def main():
    if (
        not DELAYS_H
        or len(set(DELAYS_H)) != len(DELAYS_H)
        or 0.0 not in DELAYS_H
        or any(
            not np.isfinite(h) or h < 0
            for h in DELAYS_H
        )
    ):
        raise ValueError(
            "DELAYS_H must contain unique nonnegative values, including 0."
        )

    if SCORE_LOTS < 1:
        raise ValueError("SCORE_LOTS must be positive.")

    if not INPUT.is_file():
        raise SystemExit(
            f"Missing input: {INPUT}\n"
            "Run machine_transfer_calibration.py --stage zero-shot first."
        )

    data = pd.read_csv(
        INPUT, parse_dates=["runstart", "runend"]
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
        raise ValueError("Duplicate wafer IDs.")
    if data["runend"].lt(data["runstart"]).any():
        raise ValueError("Reversed processing intervals.")
    if not np.isfinite(
        data[[TARGET, "source_mean", "rf"]].to_numpy()
    ).all():
        raise ValueError("Nonfinite targets or predictions.")

    records = []
    manifests = []

    for machine, wafers in data.groupby("machine", sort=True):
        machine_records, machine_manifest = evaluate_machine(
            machine, wafers
        )
        if not machine_records:
            raise ValueError(
                f"{machine}: no complete paired window. "
                "Try reducing SCORE_LOTS."
            )
        records.extend(machine_records)
        manifests.extend(machine_manifest)

    windows = pd.DataFrame(records)
    manifest = pd.DataFrame(manifests)

    # Verify that calibration samples do not change with delay.
    keys = ["machine", "window", "policy"]
    calibration_check = windows.groupby(keys)[
        "calibration_wafer_ids"
    ].nunique()
    assert calibration_check.eq(1).all()

    # On COMMON wafers, frozen predictions must be delay-invariant.
    common = windows.loc[windows["mode"].eq("common")]

    assert common.groupby(keys)[
        "score_wafer_ids"
    ].nunique().eq(1).all()

    error_spread = (
        common.groupby(keys)[ERROR_COLUMNS].max()
        - common.groupby(keys)[ERROR_COLUMNS].min()
    ).abs()

    max_difference = error_spread.to_numpy().max()
    assert max_difference < 1e-12, max_difference

    # Average windows within machines, then weight machines equally.
    fields = [
        "calibration_wafers",
        "calibration_lots",
        "startup_span_h",
        "recorded_finishes_while_waiting",
        "recorded_lots_while_waiting",
        "score_wafers",
        *ERROR_COLUMNS,
    ]

    by_machine = windows.groupby(
        ["machine", "mode", "policy", "delay_h"]
    )[fields].mean()

    summary = by_machine.groupby(
        level=["mode", "policy", "delay_h"]
    ).mean()

    print("Fixed, paired startup windows")
    print(
        manifest.groupby("machine")
        .agg(startup_windows=("window", "size"))
        .to_string()
    )

    print("\nSTARTUP AND WAITING")
    print("Averages: windows within machine, then equal machine weights.")
    print(
        summary.xs("common", level="mode")[[
            "calibration_wafers",
            "calibration_lots",
            "startup_span_h",
            "recorded_finishes_while_waiting",
            "recorded_lots_while_waiting",
        ]].round(4).to_string()
    )

    for mode in ("immediate", "common"):
        print(f"\n{mode.upper()} comparison")
        print("MAE unit: WIWNU percentage points")
        print(
            summary.xs(mode, level="mode")[[
                "score_wafers", *ERROR_COLUMNS
            ]].round(4).to_string()
        )

    print(
        "\nPairing check passed. Maximum COMMON MAE difference "
        f"across delays: {max_difference:.12f}"
    )

    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(OUTPUT / "fixed_windows.csv", index=False)
    windows.to_csv(OUTPUT / "paired_window_results.csv", index=False)
    by_machine.to_csv(OUTPUT / "paired_by_machine.csv")
    summary.to_csv(OUTPUT / "paired_summary.csv")

    print(f"\nSaved results: {OUTPUT}")
    print(
        "Waiting counts refer only to recorded wafers outside "
        "the calibration lots; they are not full factory throughput."
    )


if __name__ == "__main__":
    main()