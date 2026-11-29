from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT = (
    ROOT
    / "results/test/five_wafer_calibration"
    / "test_window_results.csv"
)
OUTPUT = INPUT.parent / "stability"

# Analyze the previously specified primary evaluation only.
PRIMARY_MODE = "immediate"
PRIMARY_DELAY_H = 0.0
EPS = 1e-12

COMPARISONS = {
    "local_vs_source": ("local_mean_mae", "source_mean_mae"),
    "local_vs_raw_rf": ("local_mean_mae", "raw_rf_mae"),
    "corrected_vs_source": ("corrected_rf_mae", "source_mean_mae"),
    "corrected_vs_raw_rf": ("corrected_rf_mae", "raw_rf_mae"),
}


def load_primary():
    if not INPUT.is_file():
        raise FileNotFoundError(f"Missing results: {INPUT}")

    data = pd.read_csv(INPUT)

    required = {
        "machine", "window", "mode", "delay_h",
        "window_start", "calibration_wafers",
        "score_lots", "score_wafers",
        *{
            column
            for pair in COMPARISONS.values()
            for column in pair
        },
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    primary = data.loc[
        data["mode"].eq(PRIMARY_MODE)
        & data["delay_h"].eq(PRIMARY_DELAY_H)
    ].copy()

    if primary.empty:
        raise ValueError("No primary evaluation rows found.")
    if primary.duplicated(["machine", "window"]).any():
        raise ValueError("Duplicate machine-window records.")
    if primary[list(required)].isna().any().any():
        raise ValueError("Missing values in required fields.")
    if not primary["calibration_wafers"].eq(5).all():
        raise ValueError("Expected exactly 5 calibration wafers.")
    if not primary["score_lots"].eq(10).all():
        raise ValueError("Expected 10 scoring lots per window.")

    error_columns = sorted({
        column
        for pair in COMPARISONS.values()
        for column in pair
    })
    errors = primary[error_columns].to_numpy()
    if not np.isfinite(errors).all() or (errors < 0).any():
        raise ValueError("Invalid MAE values.")

    primary["window_start"] = pd.to_datetime(
        primary["window_start"]
    )
    return primary


def paired_comparisons(primary):
    parts = []

    for name, (candidate, baseline) in COMPARISONS.items():
        part = primary[[
            "machine", "window", "window_start", "score_wafers"
        ]].copy()

        part["comparison"] = name
        part["baseline_mae"] = primary[baseline]
        part["candidate_mae"] = primary[candidate]
        part["gain_pp"] = (
            part["baseline_mae"] - part["candidate_mae"]
        )

        part["win"] = part["gain_pp"].gt(EPS)
        part["loss"] = part["gain_pp"].lt(-EPS)
        part["tie"] = ~(part["win"] | part["loss"])
        part["deterioration_pp"] = (
            -part["gain_pp"]
        ).clip(lower=0)

        parts.append(part)

    return pd.concat(parts, ignore_index=True)


def summarize(paired):
    by_machine = paired.groupby(
        ["comparison", "machine"], sort=True
    ).agg(
        windows=("window", "size"),
        baseline_mae=("baseline_mae", "mean"),
        candidate_mae=("candidate_mae", "mean"),
        mean_gain_pp=("gain_pp", "mean"),
        median_gain_pp=("gain_pp", "median"),
        win_pct=("win", "mean"),
        loss_pct=("loss", "mean"),
        worst_window_loss_pp=("deterioration_pp", "max"),
    )

    by_machine[["win_pct", "loss_pct"]] *= 100

    # Preserve the original equal-machine aggregation.
    overall = by_machine.groupby(level="comparison")[[
        "baseline_mae",
        "candidate_mae",
        "mean_gain_pp",
        "win_pct",
        "loss_pct",
    ]].mean()

    overall["relative_gain_pct"] = (
        100 * overall["mean_gain_pp"]
        / overall["baseline_mae"].replace(0, np.nan)
    )

    # Worst loss is the largest observed window deterioration,
    # rather than the average of machine-specific worst losses.
    overall["worst_window_loss_pp"] = paired.groupby(
        "comparison"
    )["deterioration_pp"].max()

    counts = paired.groupby("comparison").agg(
        windows=("window", "size"),
        wins=("win", "sum"),
        losses=("loss", "sum"),
        ties=("tie", "sum"),
    )

    return by_machine, overall, counts


def plot_local_mean(paired):
    fig, axes = plt.subplots(
        1, 2, figsize=(12, 5), layout="constrained",
        sharey=True,
    )
    rng = np.random.default_rng(42)
    machines = sorted(paired["machine"].unique())

    for ax, comparison, title in zip(
        axes,
        ("local_vs_source", "local_vs_raw_rf"),
        ("Against source mean", "Against unadjusted RF"),
    ):
        rows = paired.loc[
            paired["comparison"].eq(comparison)
        ]

        for y, machine in enumerate(machines):
            gains = rows.loc[
                rows["machine"].eq(machine), "gain_pp"
            ].to_numpy()

            jitter = rng.uniform(-0.12, 0.12, len(gains))
            colors = np.where(
                gains >= 0, "#196F7A", "#BD541A"
            )

            ax.scatter(
                gains, y + jitter,
                c=colors, s=35, alpha=0.8,
            )
            ax.scatter(
                gains.mean(), y,
                marker="D", color="black", s=50,
                label="Machine mean" if y == 0 else None,
                zorder=3,
            )

        ax.axvline(0, color="#66717B", linestyle="--")
        ax.set_title(title)
        ax.set_xlabel(
            "Baseline MAE minus local-mean MAE (pp)\n"
            "Positive = improvement"
        )
        ax.set_yticks(range(len(machines)), labels=machines)
        ax.grid(axis="x", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)

    fig.suptitle(
        "Five-wafer local mean: gains across startup windows\n"
        "Each circle represents one scoring window"
    )
    fig.savefig(
        OUTPUT / "local_mean_window_gains.png",
        dpi=200,
        facecolor="white",
    )
    plt.close(fig)


def main():
    primary = load_primary()
    paired = paired_comparisons(primary)
    by_machine, overall, counts = summarize(paired)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("PRIMARY EVALUATION STABILITY")
    print(
        f"{primary['machine'].nunique()} machines, "
        f"{len(primary)} windows, "
        f"{int(primary['score_wafers'].sum())} scored wafer records"
    )
    print("Positive gain = lower MAE than the comparison baseline.")

    print("\nOVERALL PAIRED COMPARISONS")
    print("MAE and gain units: WIWNU percentage points")
    print(
        overall[[
            "baseline_mae",
            "candidate_mae",
            "mean_gain_pp",
            "relative_gain_pct",
            "win_pct",
            "loss_pct",
            "worst_window_loss_pp",
        ]].round(4).to_string()
    )
    print(
        "\nWin/loss percentages average within machines first, "
        "then give machines equal weight."
    )

    print("\nPOOLED WINDOW COUNTS")
    print(counts.to_string())
    print(
        "These are raw counts; their proportions can differ "
        "from the equal-machine percentages above."
    )

    for comparison in (
        "local_vs_source",
        "local_vs_raw_rf",
    ):
        print(f"\nBY MACHINE: {comparison}")
        print(
            by_machine.xs(
                comparison, level="comparison"
            ).round(4).to_string()
        )

    worst_parts = []
    for comparison in COMPARISONS:
        losses = (
            paired.loc[
                paired["comparison"].eq(comparison)
                & paired["loss"]
            ]
            .sort_values("gain_pp")
            .head(5)
        )
        worst_parts.append(losses)

        print(f"\nWORST LOSING WINDOWS: {comparison}")
        if losses.empty:
            print("No losing windows observed.")
        else:
            print(
                losses[[
                    "machine", "window", "window_start",
                    "score_wafers", "baseline_mae",
                    "candidate_mae", "gain_pp",
                ]].round(4).to_string(index=False)
            )

    paired.to_csv(
        OUTPUT / "paired_window_gains.csv", index=False
    )
    by_machine.to_csv(OUTPUT / "stability_by_machine.csv")
    overall.to_csv(OUTPUT / "stability_summary.csv")
    counts.to_csv(OUTPUT / "window_win_loss_counts.csv")
    pd.concat(worst_parts, ignore_index=True).to_csv(
        OUTPUT / "worst_losing_windows.csv", index=False
    )
    plot_local_mean(paired)

    print(f"\nSaved results: {OUTPUT}")
    print(
        "Worst-window loss describes deterioration in window MAE, "
        "not the maximum error of an individual wafer."
    )


if __name__ == "__main__":
    main()