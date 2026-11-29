from pathlib import Path

import numpy as np
import pandas as pd

from machine5_matched_validation import TARGET, load_wafers, match_wafers
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
TARGET_MACHINE = "machine_5"
PEERS = ["machine_2", "machine_3", "machine_4", "machine_6"]

validation, scale = load_wafers(ROOT)
validation = validation.loc[
    validation["machine"].isin([TARGET_MACHINE, *PEERS])
].copy()
validation["quarter"] = validation["runstart"].dt.to_period("Q")

matches = match_wafers(validation, scale, days=30, max_distance=0.50)
matches = matches.merge(
    validation[["wafer_id", "quarter"]], on="wafer_id", validate="one_to_one"
)

target = validation.loc[validation["machine"].eq(TARGET_MACHINE)]
peer_data = validation.loc[validation["machine"].isin(PEERS)]
peer_means = peer_data.groupby(["quarter", "machine"])[TARGET].mean()
equal_mean = peer_means.unstack().reindex(columns=PEERS).mean(
    axis=1, skipna=False
)

summary = target.groupby("quarter")[TARGET].agg(
    total_n="size", machine5_all_mean="mean"
)
summary = summary.join(matches.groupby("quarter").agg(
    matched_n=("wafer_id", "size"),
    machine5_matched_mean=("machine5_wiwnu_pct", "mean"),
    matched_peer_mean=("matched_mean_wiwnu_pct", "mean"),
))
summary = summary.join(equal_mean.rename("equal_peer_mean"))
summary["matched_n"] = summary["matched_n"].fillna(0).astype(int)
summary["match_rate_pct"] = 100 * summary["matched_n"] / summary["total_n"]

# A and B share the quarterly baseline. B and C share the matched target wafers.
summary["A_pp"] = summary["machine5_all_mean"] - summary["equal_peer_mean"]
summary["B_pp"] = summary["machine5_matched_mean"] - summary["equal_peer_mean"]
summary["C_pp"] = summary["machine5_matched_mean"] - summary["matched_peer_mean"]

# Each neighbor use gets the quarterly mean of its own machine.
# Use the target wafer's quarter, as in the equal-weight baseline.
neighbor_ids = matches["matched_wafer_ids"].str.split("|")
neighbors = matches[["quarter"]].assign(peer_id=neighbor_ids).explode("peer_id")
neighbors["machine"] = neighbors["peer_id"].map(
    peer_data.set_index("wafer_id")["machine"]
)
neighbors = neighbors.join(
    peer_means.rename("quarterly_machine_mean"), on=["quarter", "machine"]
)
weighted_mean = neighbors.groupby("quarter")["quarterly_machine_mean"].mean()
summary = summary.join(weighted_mean.rename("weighted_peer_mean"))

summary["target_selection_pp"] = summary["B_pp"] - summary["A_pp"]
summary["peer_composition_pp"] = summary["equal_peer_mean"] - summary["weighted_peer_mean"]
summary["peer_wafer_selection_pp"] = summary["weighted_peer_mean"] - summary["matched_peer_mean"]

gaps = ["A_pp", "B_pp", "C_pp"]
effects = ["target_selection_pp", "peer_composition_pp", "peer_wafer_selection_pp"]
comparable = summary.dropna(subset=gaps + effects)
if comparable.empty:
    raise ValueError("No quarter has both a complete baseline and matched wafers.")

overall = pd.Series(
    np.average(
        comparable[gaps + effects].to_numpy(),
        axis=0,
        weights=comparable["matched_n"],
    ),
    index=gaps + effects,
)

print(summary[["total_n", "matched_n", "match_rate_pct", *gaps, *effects]]
      .round(3).to_string())
print("\nOverall, weighted by matched wafers per quarter (pp)")
print(overall.round(3).to_string())
print("\nNeighbor selections, including repeat uses of the same wafer")
print(neighbors["machine"].value_counts().reindex(PEERS, fill_value=0).to_string())

fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
quarters = pd.period_range(summary.index.min(), summary.index.max(), freq="Q")
plot_data = summary.reindex(quarters)
x = np.arange(len(quarters))

for column, label, color in [
    ("A_pp", "A: Full quarterly comparison", "#626B76"),
    ("B_pp", "B: Matched M5 wafers, quarterly peers", "#196F7A"),
    ("C_pp", "C: Matched M5 wafers and peers", "#BD541A"),
]:
    left.plot(x, plot_data[column], "o-", color=color, label=label)

left.set_xticks(x, [str(quarter) for quarter in quarters])
left.set_ylabel("Machine 5 minus comparison (pp)")
left.set_title("WIWNU gap by quarter")
left.legend(frameon=False, fontsize=8)

bars = right.bar(
    ["Machine 5\nwafer selection", "Peer-machine\ncomposition", "Peer-wafer\nselection"],
    overall[effects], color=["#626B76", "#196F7A", "#BD541A"],
)
right.axhline(0, color="#626B76", linewidth=0.8)
right.bar_label(bars, fmt="%+.3f", padding=4)
right.margins(y=0.2)
right.set_ylabel("Change in WIWNU gap (pp)")
right.set_title(f"Overall gap: {overall['A_pp']:+.3f} to {overall['C_pp']:+.3f} pp")

for ax in (left, right):
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

csv_path = ROOT / "results/validation/machine5_matched_quarterly.csv"
fig_path = ROOT / "results/figures/machine5_matched_quarterly.png"
csv_path.parent.mkdir(parents=True, exist_ok=True)
fig_path.parent.mkdir(parents=True, exist_ok=True)
summary.to_csv(csv_path)
fig.savefig(fig_path, dpi=180)
plt.close(fig)
print(f"\nSaved table: {csv_path}\nSaved figure: {fig_path}")