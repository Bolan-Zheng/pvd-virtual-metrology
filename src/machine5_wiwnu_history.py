from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
thickness_cols = [f"RAW_VALUE_t_{i}" for i in range(1, 18)]
peers = ["machine_1", "machine_2", "machine_3", "machine_4", "machine_6"]
target = "machine_5"
machines = [*peers, target]

raw = pd.read_csv(
    root / "data/raw/apc_spc_AlCu_inputs_outputs.csv",
    sep=";",
    skiprows=1,
    usecols=["wafer_id", *thickness_cols],
)
manifest = pd.read_csv(
    root / "results/data_audit/split_manifest.csv",
    usecols=["wafer_id", "machine", "runstart"],
    parse_dates=["runstart"],
)
wafers = manifest.merge(raw, on="wafer_id", validate="one_to_one")
wafers = wafers.loc[wafers["machine"].isin(machines)].copy()

thickness = wafers[thickness_cols]
valid = (
    np.isfinite(thickness).all(axis=1)
    & thickness.gt(0).all(axis=1)
    & wafers["runstart"].notna()
)
wafers = wafers.loc[valid].copy()
thickness = wafers[thickness_cols]
wafers["wiwnu_pct"] = (
    100 * thickness.std(axis=1, ddof=0) / thickness.mean(axis=1)
)
wafers["quarter"] = wafers["runstart"].dt.to_period("Q")

grouped = wafers.groupby(["quarter", "machine"])["wiwnu_pct"]
means = grouped.mean().unstack().reindex(columns=machines)
counts = (
    grouped.size().unstack()
    .reindex(index=means.index, columns=machines)
    .fillna(0)
    .astype(int)
)

peers_without_1 = [machine for machine in peers if machine != "machine_1"]
last_m1_quarter = means["machine_1"].last_valid_index()
if last_m1_quarter is None:
    raise ValueError("No valid WIWNU records for Machine 1.")

all_six_present = means[machines].notna().all(axis=1)
later_five_present = (
    (means.index > last_m1_quarter)
    & means[[target, *peers_without_1]].notna().all(axis=1)
)

summary = counts.add_prefix("n_")
summary["machine_5_mean_pct"] = means[target]
summary["other_five_mean_pct"] = means[peers].mean(axis=1).where(all_six_present)
summary["later_other_four_mean_pct"] = (
    means[peers_without_1].mean(axis=1).where(later_five_present)
)
reference = summary["other_five_mean_pct"].combine_first(
    summary["later_other_four_mean_pct"]
)
summary["gap_pp"] = summary["machine_5_mean_pct"] - reference

print(f"Last quarter with Machine 1 records: {last_m1_quarter}")
print(summary.loc[means[target].notna()].round(3).to_string(na_rep="—"))

comparable = summary.index[reference.notna()]
if comparable.empty:
    raise ValueError("No quarters have the required comparison data.")

quarters = pd.period_range(comparable.min(), comparable.max(), freq="Q")
series = summary.reindex(quarters)
x = np.arange(len(quarters))

fig, ax = plt.subplots(figsize=(10, 4.6), layout="constrained")
ax.plot(x, series["machine_5_mean_pct"], "o-", color="#BD541A", label="Machine 5")
ax.plot(
    x, series["other_five_mean_pct"], "o-", color="#196F7A",
    label="Machines 1, 2, 3, 4, and 6 (equal-weight mean)",
)
ax.plot(
    x, series["later_other_four_mean_pct"], "s--", color="#626B76",
    label="Machines 2, 3, 4, and 6 (after Machine 1 records end)",
)
ax.set_xticks(x, [str(quarter) for quarter in quarters], rotation=45, ha="right")
ax.set_ylabel("Mean measured WIWNU (%)")
ax.set_title("Quarterly WIWNU on Machine 5 and comparison machines")
ax.grid(axis="y", alpha=0.25)
ax.legend(frameon=False)

output = root / "results/figures/machine5_wiwnu_history.png"
output.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(output, dpi=180)
plt.close(fig)
print(f"\nSaved figure: {output}")