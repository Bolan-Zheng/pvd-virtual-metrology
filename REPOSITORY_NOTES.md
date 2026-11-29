# Repository preparation notes

Prepared for Bolan Zheng as a private working copy on 2026-11-29.

## Changes from the supplied archive

- Retained the team notebook, follow-up Python source, environment files, and saved results.
- Omitted virtual environments, Python caches, classroom feedback files, raw CSV, and processed Parquet copies.
- Cleared notebook outputs, execution counters, and execution-timing metadata. Replaced one machine-specific Windows project directory in notebook cell 73 with `Path.cwd()`; the notebook should run from the repository root.
- Replaced absolute Windows input paths in saved JSON with relative project paths.
- Fixed the default project directory in `machine5_matched_validation.py` to resolve the repository root from `src/`.
- Made `machine_calibration_final_test.py` record a relative input path in its generated protocol.
- Added README, data instructions, and .gitignore.

## Verification

- Parsed all 18 Python scripts successfully.
- Ran `machine_calibration_final_test.py` using the included predictions and manifest.
- Ran `machine_calibration_stability.py` to regenerate stability tables and its figure.
- Confirmed 42 primary windows on five machines and a 9.167626% machine-averaged MAE reduction for local means versus RF without target-machine history.
- Full raw-data preprocessing and model retraining were not rerun during repository preparation.
- The archived uv environment has not been installed or verified in this review environment.

Review runtime: Python 3.12.14; numpy 2.3.5, pandas 2.2.3, matplotlib 3.10.8, sklearn 1.8.0.

Repository destination: https://github.com/Bolan-Zheng/pvd-virtual-metrology (private).
