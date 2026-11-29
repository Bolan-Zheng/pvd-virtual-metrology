from pathlib import Path

import numpy as np
import pandas as pd

BUDGETS = (1, 2, 3, 4, 5, 6, 8, 12, 16)
SCORE_LOTS = 10
TARGET = "wiwnu_pct"

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/validation/machine_transfer_calibration"
INPUT = OUTPUT / "zero_shot_predictions.csv"


def evaluate_machine(machine, wafers):
    wafers = wafers.sort_values(["runstart", "wafer_id"])
    lots = (
        wafers.groupby("lot")
        .agg(first=("runstart", "min"), last=("runend", "max"), n=("wafer_id", "size"))
        .sort_values("first", kind="stable")
    )
    start, window = 0, 0
    records = []

    while start < len(lots):
        counts = lots["n"].iloc[start:].cumsum()
        warmup_stop = start + counts.searchsorted(max(BUDGETS)) + 1
        if warmup_stop > len(lots):
            break

        warmup_lots = lots.iloc[start:warmup_stop]
        warmup = wafers.loc[wafers["lot"].isin(warmup_lots.index)]

        # Every budget uses the same scoring lots, after the full calibration block.
        score_start = lots["first"].searchsorted(
            warmup_lots["last"].max(), side="right"
        )
        score_lots = lots.iloc[score_start:score_start + SCORE_LOTS]
        if len(score_lots) < SCORE_LOTS:
            break

        score = wafers.loc[wafers["lot"].isin(score_lots.index)]
        actual = score[TARGET].to_numpy()
        rf = score["rf"].to_numpy()
        source_mae = np.abs(actual - score["source_mean"].to_numpy()).mean()
        raw_rf_mae = np.abs(actual - rf).mean()
        window += 1

        for k in BUDGETS:
            sample = warmup.head(k)
            local_mean = sample[TARGET].mean()
            offset = (sample[TARGET] - sample["rf"]).mean()

            local_mae = np.abs(actual - local_mean).mean()
            corrected_mae = np.abs(actual - (rf + offset)).mean()
            process_span = sample["runend"].max() - warmup_lots["first"].iloc[0]

            records.append({
                "machine": machine,
                "window": window,
                "wafers_measured": k,
                "lots_sampled": sample["lot"].nunique(),
                "process_span_hours": process_span / pd.Timedelta(hours=1),
                "score_wafers": len(score),
                "source_mean_mae": source_mae,
                "raw_rf_mae": raw_rf_mae,
                "local_mean_mae": local_mae,
                "rf_with_offset_mae": corrected_mae,
                "local_mean_win_pct": 100 * (local_mae < source_mae),
                "rf_with_offset_win_pct": 100 * (corrected_mae < source_mae),
            })

        # Start the next simulation after this scoring block has finished.
        start = lots["first"].searchsorted(score_lots["last"].max(), side="right")

    return records


def main():
    if not INPUT.is_file():
        raise SystemExit(
            f"Run machine_transfer_calibration.py --stage zero-shot first.\nMissing {INPUT}"
        )

    data = pd.read_csv(INPUT, parse_dates=["runstart", "runend"])
    required = [
        "machine", "wafer_id", "lot", "runstart", "runend",
        TARGET, "source_mean", "rf",
    ]
    if data[required].isna().any().any() or data["wafer_id"].duplicated().any():
        raise ValueError("Check for missing required fields or duplicate wafers.")

    records = []
    for machine, wafers in data.groupby("machine"):
        machine_records = evaluate_machine(machine, wafers)
        if not machine_records:
            raise ValueError(
                f"{machine} has no complete window. Reduce the largest budget or SCORE_LOTS."
            )
        records.extend(machine_records)

    windows = pd.DataFrame(records)
    budget = "wafers_measured"
    fields = [
        "lots_sampled", "source_mean_mae", "raw_rf_mae",
        "local_mean_mae", "rf_with_offset_mae",
        "local_mean_win_pct", "rf_with_offset_win_pct",
    ]

    # Average windows within a machine, then give each machine equal weight.
    by_machine = windows.groupby(["machine", budget])[fields].mean()
    overall = by_machine.groupby(level=budget).mean()
    overall.insert(
        1, "median_process_span_h",
        windows.groupby(budget)["process_span_hours"].median(),
    )
    counts = windows.loc[windows[budget].eq(BUDGETS[0])].groupby("machine").agg(
        windows=("window", "size"),
        score_wafers=("score_wafers", "sum"),
    )

    print("Non-overlapping startup windows")
    print(counts.to_string())
    print(
        f"\nZero-wafers MAE: source mean {overall['source_mean_mae'].iloc[0]:.4f}"
        f" | unadjusted RF {overall['raw_rf_mae'].iloc[0]:.4f}"
    )
    print("\nBudget comparison (MAE in WIWNU percentage points)")
    print(overall.drop(columns=["source_mean_mae", "raw_rf_mae"]).round(4).to_string())
    print("\nWin percentages compare with the source mean on the same window.")

    windows.to_csv(OUTPUT / "budget_windows.csv", index=False)
    by_machine.to_csv(OUTPUT / "budget_by_machine.csv")
    overall.to_csv(OUTPUT / "budget_summary.csv")


if __name__ == "__main__":
    main()