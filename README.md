# AlCu PVD Virtual Metrology and Cross-Machine Calibration

CMU Team 16 course project, with follow-up analysis by Bolan Zheng.
Prepared as a private working repository.

## Research question

How reliably can process data predict within-wafer film thickness nonuniformity,
and how much target-machine metrology is needed when predictions transfer poorly
across machines?

The target is a WIWNU proxy computed as 100 times the population standard deviation
divided by the mean of 17 thickness measurements. Errors are reported in WIWNU
percentage points.

## Team and individual contributions

The shared preprocessing and main modeling notebook is `01_data_preparation.ipynb`.
The baseline pipeline, data splits, and main model results are team work. The first
missingness script explicitly credits Justin's split, which is retained here.
Shared notebook results are presented as team outcomes.

Bolan Zheng's follow-up contributions are implemented in `src/`:

- Mapped sensor missingness by machine and quarter, then evaluated sensor ablation
  and an equipment-mean fallback.
- Investigated machine-specific prediction failures using matched process and time
  comparisons and checks on training-data explanations.
- Implemented and compared local-mean calibration and random forest bias correction
  using a small number of target-machine observations.
- Evaluated chronological windows, calibration budgets, delays, stability, shrinkage,
  and individual failure cases.

These analyses use team-generated manifests, predictions, and model settings.
The project combines team modeling with individual follow-up investigations.

## Findings

| Analysis | Result | Evaluation scope |
| --- | --- | --- |
| Main team model | RF MAE 0.2046 versus equipment-mean MAE 0.2727, a 25.0% reduction | 4,162 development wafers and 1,043 later test wafers |
| Matched machine-5 comparison | Mean nonuniformity gap about 0.40 percentage points | 146 matched validation wafers, 30-day window, distance threshold 0.5 |
| Five-wafer local mean | MAE 0.3741 versus 0.4118 for RF without target-machine training history, a 9.17% reduction | 42 chronological windows on five machines |
| Five-wafer RF bias correction | MAE 0.3760, an 8.71% reduction versus the same RF comparison | Same primary windows and machine averaging |

The calibration protocol uses five early recorded target-machine wafers in each
window and scores ten subsequent lots. It averages windows within each machine,
then gives the five machines equal weight. Local means improved 30 of 42 windows
in an unweighted window count. Machine-6 average MAE increased with local means,
while RF bias correction performed better on that machine.

The later calibration evaluation reuses the period previously evaluated for the
original models. It is a retrospective transfer study. The protocol records this
prior use. `results/calibration_shrinkage/` and the late machine-6 timing check are
follow-up exploratory analyses. Measurements and timing come from the recorded
dataset; the results quantify prediction error and calibration tradeoffs.

## Repository contents

- `01_data_preparation.ipynb` - shared preparation, baseline modeling, and evaluation.
- `src/01_*` through `src/04_*` - initial missingness, plotting, ablation, and fallback.
- `src/machine5_*` - matched comparisons, offsets, and early calibration investigation.
- `src/machine_transfer_calibration.py` - source-only RF fitting and transfer analysis.
- `src/machine_calibration_*` - calibration budget, timing, later-period evaluation,
  stability, shrinkage, and failure review.
- `src/machine6_late_calibration_check.py` - retrospective calibration-timing check.
- `results/` - recorded manifests, model settings, predictions, metrics, and figures.
- `data/README.md` - source dataset and placement instructions.
- `pyproject.toml`, `uv.lock` - archived project environment specification.

## Run the saved-prediction evaluation

From this repository's root, with NumPy, pandas, and Matplotlib installed:

```bash
python src/machine_calibration_final_test.py
python src/machine_calibration_stability.py
```

Both scripts read the included prediction and manifest CSVs and regenerate their
result files under `results/test/five_wafer_calibration/`.

The first command checks chronological separation, lot separation, and prediction
metadata before calculating the calibration scores. The second analyzes stability
and saves a figure.

For the archived full project environment, install uv and run:

```bash
uv sync --locked
```

The supplied environment specification requires Python 3.13 or newer. The saved-
prediction evaluation has also been checked using the available review environment;
see `REPOSITORY_NOTES.md` for its versions and verification scope.

For raw-data analyses, first obtain the dataset as described in `data/README.md`.
Run the notebook in order to regenerate the shared preprocessing and baseline
outputs. Run scripts from the repository root. Follow-up examples include:

```bash
python src/01_missingness_by_machine_time.py
python src/02_plot_missingness.py
python src/03_machine4_sensor_ablation.py
python src/04_equipment_mean_fallback.py
python src/machine5_matched_validation.py
python src/machine_transfer_calibration.py
```

`machine_calibration_budget.py`, `machine_calibration_delay_paired.py`, and
`machine_calibration_startup.py` use the saved validation transfer predictions.
`machine_calibration_shrinkage.py` uses saved paired validation windows and later-
period predictions. The raw-data failure review requires the original CSV.

## Attribution and sharing

This repository includes shared team code and Bolan's follow-up analyses. Keep
existing credit and identify team-level results when describing this work.
Before making a public version, agree with teammates on the shared files, contributor
names, and presentation of results, and check applicable course and dataset terms.
A public portfolio can link to a jointly maintained team repository or contain an
attributed selection of individual analyses.
