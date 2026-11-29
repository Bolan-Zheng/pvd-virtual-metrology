from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
output_dir = ROOT / "results" / "ta_followup"
rates = pd.read_csv(output_dir / "missingness_by_machine_quarter.csv")

features = ["POWER_TARGET_DEP1_R", "TEMP_PLATEN_SAFETY_RUN_S"]
machines = sorted(rates["machine"].unique())
quarters = sorted(rates["quarter"].unique())
cmap = plt.get_cmap("viridis").with_extremes(bad="#dddddd")

fig, axes = plt.subplots(1, 2, figsize=(13, 4), layout="constrained")

for ax, feature in zip(axes, features):
    grid = rates.pivot(index="machine", columns="quarter", values=feature)
    grid = grid.reindex(index=machines, columns=quarters)

    heatmap = ax.imshow(grid.to_numpy(), cmap=cmap, vmin=0, vmax=100, aspect="auto")
    ax.set_title(feature)
    ax.set_xticks(range(len(quarters)), quarters, rotation=45, ha="right")
    ax.set_yticks(range(len(machines)), machines)

fig.colorbar(heatmap, ax=axes, label="Missing readings (%)")
fig.suptitle("APC missingness by machine and quarter")
fig.savefig(output_dir / "missingness_two_features.png", dpi=180)
plt.close(fig)