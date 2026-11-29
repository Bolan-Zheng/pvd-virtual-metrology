# Data

The project uses the AlCu PVD dataset referenced in the original notebook at
https://doi.org/10.5281/zenodo.23442538.

Download the source file from its publisher and place it at
`data/raw/apc_spc_AlCu_inputs_outputs.csv` to run the full notebook and raw-data analyses.
The notebook expects a semicolon-delimited file with one initial metadata row.
Consult the publisher's current dataset license and citation metadata when sharing data.

Raw CSV and processed Parquet copies are omitted from this repository package.
Saved split manifests, predictions, and evaluation results are retained under `results/`,
so the five-wafer evaluation can run without downloading the original dataset.
