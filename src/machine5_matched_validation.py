"""Compare measured WIWNU on Machine 5 and nearby validation wafers."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


FEATURES = [
    "VOLTS_TARGET_DEP1_A",
    "POWER_TARGET_DEP1_A",
    "POWER_TARGET_SPS_DEP1_A",
    "AMPS_TARGET_20_90_DELTA_DEP1",
    "T_DEP1_PROCESS",
]
THICKNESS = [f"RAW_VALUE_t_{i}" for i in range(1, 18)]
TARGET = "wiwnu_pct"
NEIGHBORS = 5


def load_wafers(project):
    raw = pd.read_csv(
        project / "data/raw/apc_spc_AlCu_inputs_outputs.csv",
        sep=";",
        skiprows=1,
        usecols=["wafer_id", *FEATURES, *THICKNESS],
    )
    manifest = pd.read_csv(
        project / "results/data_audit/split_manifest.csv",
        usecols=["wafer_id", "lot", "machine", "runstart", "split"],
        parse_dates=["runstart"],
    )
    wafers = manifest.merge(raw, on="wafer_id", how="left", validate="one_to_one")
    source_train = wafers.loc[
        wafers["split"].eq("train") & wafers["machine"].ne("machine_5"), FEATURES
    ]
    scale = source_train.quantile(0.75) - source_train.quantile(0.25)
    if not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Matching inputs must have a positive source-training IQR.")

    validation = wafers.loc[wafers["split"].eq("validation")].copy()
    usable = (
        np.isfinite(validation[FEATURES + THICKNESS]).all(axis=1)
        & validation[THICKNESS].gt(0).all(axis=1)
        & validation["runstart"].notna()
    )
    dropped = len(validation) - int(usable.sum())
    if dropped:
        print(f"Excluded {dropped} validation wafers with unusable inputs or thickness.")
    validation = validation.loc[usable].copy()
    thickness = validation[THICKNESS]
    validation[TARGET] = 100 * thickness.std(axis=1, ddof=0) / thickness.mean(axis=1)
    return validation, scale


def match_wafers(validation, scale, days, max_distance):
    target = validation.loc[validation["machine"].eq("machine_5")]
    comparators = validation.loc[validation["machine"].ne("machine_5")]
    records = []
    for row in target.itertuples(index=False):
        eligible = comparators.loc[
            (comparators["runstart"] - row.runstart).abs().le(pd.Timedelta(days=days))
        ]
        if len(eligible) < NEIGHBORS:
            continue
        inputs = pd.Series({feature: getattr(row, feature) for feature in FEATURES})
        difference = (eligible[FEATURES] - inputs) / scale
        distances = difference.pow(2).mean(axis=1).pow(0.5)
        nearest = distances.nsmallest(NEIGHBORS)
        if nearest.iloc[-1] > max_distance:
            continue
        peers = eligible.loc[nearest.index]
        peer_mean = peers[TARGET].mean()
        records.append({
            "wafer_id": row.wafer_id,
            "lot": row.lot,
            "machine5_wiwnu_pct": row.wiwnu_pct,
            "matched_mean_wiwnu_pct": peer_mean,
            "gap_pp": row.wiwnu_pct - peer_mean,
            "farthest_match_distance": nearest.iloc[-1],
            "matched_wafer_ids": "|".join(peers["wafer_id"]),
        })
    if not records:
        raise ValueError(f"No Machine 5 wafers met the {days}-day matching criteria.")
    return pd.DataFrame.from_records(records)


def plot_matches(matches, destination):
    color = "#196F7A"
    peer = matches["matched_mean_wiwnu_pct"]
    actual = matches["machine5_wiwnu_pct"]
    gap = matches["gap_pp"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    fig.suptitle("Machine 5 had higher WIWNU than matched wafers", fontsize=17, weight="bold")
    limits = (min(peer.min(), actual.min()) - .08, max(peer.max(), actual.max()) + .08)
    axes[0].plot(limits, limits, "--", color="#66717B", linewidth=1.2, label="Equal WIWNU")
    axes[0].scatter(peer, actual, s=23, alpha=.65, color=color, edgecolors="none")
    axes[0].set(
        title="Measured WIWNU for each matched wafer",
        xlabel="Mean WIWNU of five matched wafers (%)",
        ylabel="Machine 5 WIWNU (%)",
        xlim=limits,
        ylim=limits,
        aspect="equal",
    )
    axes[0].legend(loc="lower right", frameon=False)
    axes[1].hist(gap, bins=19, color=color, edgecolor="white")
    axes[1].axvline(0, color="#66717B", linestyle="--", label="Equal WIWNU")
    axes[1].axvline(gap.mean(), color="#BD541A", linewidth=2, label=f"Mean {gap.mean():+.2f} pp")
    axes[1].set(
        title=f"{len(matches)} wafers from {matches['lot'].nunique()} Machine 5 lots",
        xlabel="Machine 5 minus matched mean (percentage points)",
        ylabel="Machine 5 wafers",
    )
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
    fig.savefig(destination, dpi=190, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parents[1])
    project = parser.parse_args().project_dir
    validation, scale = load_wafers(project)
    table_dir = project / "results/validation"
    figure_dir = project / "results/figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    for days, max_distance in [(30, 0.50), (14, 0.50), (30, 0.25)]:
        matches = match_wafers(validation, scale, days, max_distance)
        gaps = matches["gap_pp"]
        summary.append({
            "window_days": days,
            "maximum_distance": max_distance,
            "matched_machine5_wafers": len(matches),
            "machine5_lots": matches["lot"].nunique(),
            "mean_gap_pp": gaps.mean(),
            "median_gap_pp": gaps.median(),
            "fraction_above_matched_mean": gaps.gt(0).mean(),
        })
        if days == 30 and max_distance == 0.50:
            matches.to_csv(table_dir / "machine5_matched_wafer_pairs.csv", index=False)
            plot_matches(matches, figure_dir / "machine5_matched_wiwnu.png")
    summary = pd.DataFrame(summary)
    summary.to_csv(table_dir / "machine5_matched_validation_summary.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
