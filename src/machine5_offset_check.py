from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OFFSET_PP = 0.40
project_dir = Path(__file__).resolve().parents[1]
pairs_path = project_dir / "results/validation/machine5_matched_wafer_pairs.csv"
figure_path = project_dir / "results/figures/machine5_offset_check.png"

pairs = pd.read_csv(pairs_path)
before = pairs["gap_pp"].to_numpy(dtype=float)
after = before - OFFSET_PP

summary = pd.DataFrame(
    {
        "Before": [
            before.mean(),
            np.median(before),
            np.abs(before).mean(),
            np.sqrt(np.mean(before**2)),
            (before > 0).mean() * 100,
        ],
        "After": [
            after.mean(),
            np.median(after),
            np.abs(after).mean(),
            np.sqrt(np.mean(after**2)),
            (after > 0).mean() * 100,
        ],
    },
    index=[
        "Mean gap (pp)",
        "Median gap (pp)",
        "Mean absolute gap (pp)",
        "RMS gap (pp)",
        "Wafers with positive gap (%)",
    ],
)

print(f"Matched Machine 5 wafers: {len(before)}")
print(f"Offset subtracted: {OFFSET_PP:.2f} percentage points")
print(summary.to_string(float_format=lambda value: f"{value:.4f}"))

bins = np.histogram_bin_edges(np.concatenate([before, after]), bins=20)
fig, axes = plt.subplots(
    1, 2, figsize=(10, 4), sharex=True, sharey=True, layout="constrained"
)

for ax, gaps, title in zip(
    axes, (before, after), ("Original gaps", "Gaps after subtracting 0.40 pp")
):
    ax.hist(gaps, bins=bins, color="#196F7A", edgecolor="white")
    ax.axvline(0, color="#66717B", linestyle="--", label="Zero gap")
    ax.axvline(
        gaps.mean(), color="#BD541A", linewidth=2,
        label=f"Mean {gaps.mean():+.3f} pp",
    )
    ax.set_title(title)
    ax.set_xlabel("Machine 5 minus comparison value (percentage points)")
    ax.legend(frameon=False)

axes[0].set_ylabel("Machine 5 wafers")
figure_path.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(figure_path, dpi=180)
plt.close(fig)
print(f"Saved figure: {figure_path}")