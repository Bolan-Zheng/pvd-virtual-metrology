from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
WINDOW_FILE = (
    ROOT / "results/test/five_wafer_calibration"
    / "test_window_results.csv"
)
PREDICTION_FILE = (
    ROOT / "results/test/machine_holdout_predictions.csv"
)
OUTPUT = (
    ROOT / "results/test/five_wafer_calibration"
    / "failure_review/machine6_late_calibration"
)

MACHINE = "machine_6"
Y = "wiwnu_pct"
EPS = 1e-12


def print_table(frame, index=True):
    print(frame.to_string(
        index=index,
        float_format=lambda value: f"{value:.4f}",
    ))


def main():
    for path in (WINDOW_FILE, PREDICTION_FILE):
        if not path.is_file():
            raise FileNotFoundError(path)

    windows = pd.read_csv(
        WINDOW_FILE,
        parse_dates=["window_start", "calibration_ready"],
    )
    windows = windows.loc[
        windows["machine"].eq(MACHINE)
        & windows["mode"].eq("immediate")
        & windows["delay_h"].eq(0)
    ].sort_values("window")

    if windows.empty:
        raise ValueError(f"No primary windows for {MACHINE}.")
    if windows.duplicated("window").any():
        raise ValueError("Duplicate window records.")

    data = pd.read_csv(
        PREDICTION_FILE,
        parse_dates=["runstart", "runend"],
    )
    data = data.loc[data["machine"].eq(MACHINE)].copy()
    data = data.sort_values(
        ["runstart", "wafer_id"], kind="stable"
    )

    required = [
        "wafer_id", "lot", "runstart", "runend",
        Y, "rf_without", "baseline_without",
    ]
    if data[required].isna().any().any():
        raise ValueError("Missing required fields.")
    if data["wafer_id"].duplicated().any():
        raise ValueError("Duplicate wafer IDs.")
    if not np.isfinite(
        data[[Y, "rf_without", "baseline_without"]].to_numpy()
    ).all():
        raise ValueError("Nonfinite targets or predictions.")

    data["residual"] = data[Y] - data["rf_without"]
    lookup = data.set_index("wafer_id", drop=False)

    lots = (
        data.groupby("lot")
        .agg(
            first=("runstart", "min"),
            last=("runend", "max"),
        )
        .sort_values(["first", "last"], kind="stable")
    )

    records = []
    details = []
    profiles = []
    common_rows = []

    for _, row in windows.iterrows():
        window = int(row["window"])

        remaining = lots.loc[
            lots["first"].ge(row["window_start"])
        ]
        first_six = remaining.iloc[:6]

        if len(first_six) != 6:
            raise ValueError(
                f"Window {window}: fewer than 6 available lots."
            )

        pool = data.loc[
            data["lot"].isin(remaining.index)
        ].copy()

        original_ids = row["calibration_wafer_ids"].split("|")
        original_score_ids = row["score_wafer_ids"].split("|")

        calibrations = {
            "original_5": lookup.loc[original_ids].copy(),
            "lots_1_3": pool.loc[
                pool["lot"].isin(first_six.index[:3])
            ].copy(),
            "lots_4_6": pool.loc[
                pool["lot"].isin(first_six.index[3:6])
            ].copy(),
        }

        assert len(calibrations["original_5"]) == 5
        assert set(original_ids) == set(pool.head(5)["wafer_id"])

        original_score = lookup.loc[original_score_ids].copy()

        # All policies use the same future scoring wafers.
        # Restrict scoring to the original block so that the
        # original startup windows remain separated.
        excluded_lots = set().union(
            *(set(c["lot"]) for c in calibrations.values())
        )
        common_ready = max(
            c["runend"].max()
            for c in calibrations.values()
        )

        first_completion = (
            original_score.groupby("lot")["runend"].min()
        )
        eligible_lots = first_completion.index[
            first_completion.gt(common_ready)
            & ~first_completion.index.isin(excluded_lots)
        ]

        score = original_score.loc[
            original_score["lot"].isin(eligible_lots)
        ].copy()

        if score.empty:
            raise ValueError(
                f"Window {window}: no common future scoring wafers."
            )

        assert score["runend"].gt(common_ready).all()
        assert set(score["lot"]).isdisjoint(excluded_lots)

        actual = score[Y].to_numpy()
        rf = score["rf_without"].to_numpy()

        audit = score[[
            "wafer_id", "lot", "runstart", "runend",
            Y, "rf_without", "baseline_without",
        ]].copy()
        audit.insert(0, "window", window)
        common_rows.append(audit)

        detail = {
            "window": window,
            "common_lots": score["lot"].nunique(),
            "common_wafers": len(score),
            "future_mean": actual.mean(),
        }

        for policy, calibration in calibrations.items():
            mean = calibration[Y].mean()
            offset = calibration["residual"].mean()

            local_mae = np.abs(actual - mean).mean()
            corrected_mae = np.abs(
                actual - (rf + offset)
            ).mean()

            records.append({
                "window": window,
                "policy": policy,
                "cal_n": len(calibration),
                "cal_lots": calibration["lot"].nunique(),
                "startup_h": (
                    calibration["runend"].max()
                    - row["window_start"]
                ).total_seconds() / 3600,
                "common_lots": score["lot"].nunique(),
                "score_n": len(score),
                "cal_mean": mean,
                "score_mean": actual.mean(),
                "abs_mean_gap": abs(mean - actual.mean()),
                "source_mae": np.abs(
                    actual - score["baseline_without"].to_numpy()
                ).mean(),
                "raw_rf_mae": np.abs(actual - rf).mean(),
                "local_mae": local_mae,
                "corrected_mae": corrected_mae,
                "calibration_wafer_ids": "|".join(
                    calibration["wafer_id"].astype(str)
                ),
                "score_wafer_ids": "|".join(
                    score["wafer_id"].astype(str)
                ),
            })

            detail[f"{policy}_mean"] = mean
            detail[f"{policy}_local_mae"] = local_mae
            detail[f"{policy}_corrected_mae"] = corrected_mae

        details.append(detail)

        for position, lot in enumerate(first_six.index, start=1):
            group = pool.loc[pool["lot"].eq(lot)]
            profiles.append({
                "window": window,
                "relative_lot": position,
                "lot": lot,
                "n": len(group),
                "mean_wiwnu": group[Y].mean(),
                "mean_residual": group["residual"].mean(),
                "gap_from_future": (
                    group[Y].mean() - actual.mean()
                ),
            })

    results = pd.DataFrame(records)
    details = pd.DataFrame(details)
    profiles = pd.DataFrame(profiles)
    scoring = pd.concat(common_rows, ignore_index=True)

    # No scoring wafer is reused across startup windows.
    assert not scoring["wafer_id"].duplicated().any()

    fields = [
        "cal_n", "cal_lots", "startup_h", "score_n",
        "abs_mean_gap", "source_mae", "raw_rf_mae",
        "local_mae", "corrected_mae",
    ]
    summary = results.groupby("policy")[fields].mean()

    print("MACHINE 6: POST-HOC CALIBRATION TIMING CHECK")
    print(
        f"Windows: {len(windows)} | "
        f"Common scored wafers: {len(scoring)} | "
        f"Common lots: {details['common_lots'].sum()}"
    )
    print(
        "All policies use identical future samples within each window."
    )
    print(
        "Scores are restricted to the original evaluation blocks."
    )

    print("\nSUMMARY: EQUAL WINDOW WEIGHTS")
    print("MAE and mean-gap units: WIWNU percentage points")
    print_table(summary)

    print("\nWINDOW DETAILS")
    print_table(details, index=False)

    comparisons = []
    for metric in ("local_mae", "corrected_mae"):
        pivot = results.pivot(
            index="window", columns="policy", values=metric
        )

        for reference in ("original_5", "lots_1_3"):
            gain = pivot[reference] - pivot["lots_4_6"]
            comparisons.append({
                "metric": metric,
                "reference": reference,
                "late_wins": int(gain.gt(EPS).sum()),
                "late_losses": int(gain.lt(-EPS).sum()),
                "ties": int(gain.abs().le(EPS).sum()),
                "mean_gain_pp": gain.mean(),
                "worst_loss_pp": max(0.0, -gain.min()),
            })

    comparisons = pd.DataFrame(comparisons)
    print("\nLOTS 4-6 VERSUS EARLIER CALIBRATION")
    print("Positive mean gain = improvement from later calibration")
    print_table(comparisons, index=False)

    print("\nFIRST SIX LOT PROFILE: AVERAGED OVER WINDOWS")
    print_table(
        profiles.groupby("relative_lot")[[
            "n", "mean_wiwnu",
            "mean_residual", "gap_from_future",
        ]].mean()
    )

    print("\nWINDOW 9: FIRST SIX LOTS")
    print_table(
        profiles.loc[profiles["window"].eq(9)],
        index=False,
    )

    OUTPUT.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT / "window_results.csv", index=False)
    summary.to_csv(OUTPUT / "summary.csv")
    details.to_csv(OUTPUT / "window_details.csv", index=False)
    profiles.to_csv(OUTPUT / "first_six_lot_profiles.csv", index=False)
    comparisons.to_csv(OUTPUT / "paired_comparisons.csv", index=False)
    scoring.to_csv(OUTPUT / "common_scoring_wafers.csv", index=False)

    print(f"\nSaved results: {OUTPUT}")
    print(
        "Later calibration changes timing, sample composition, "
        "and potentially sample count."
    )
    print(
        "These simulated window starts are not confirmed "
        "equipment startup or maintenance events."
    )


if __name__ == "__main__":
    main()