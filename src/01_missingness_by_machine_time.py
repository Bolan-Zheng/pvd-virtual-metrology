from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "results" / "ta_followup"

raw = pd.read_csv(
    ROOT / "data" / "raw" / "apc_spc_AlCu_inputs_outputs.csv",
    sep=";",
    skiprows=1,
)
manifest = pd.read_csv(ROOT / "results" / "data_audit" / "split_manifest.csv")
feature_audit = pd.read_csv(
    ROOT / "results" / "data_audit" / "feature_decisions_validation.csv"
)
apc_columns = feature_audit["feature"].tolist()

# Reuse Justin's split and keep only training and validation wafers.
selected = manifest.loc[
    manifest["split"].isin(["train", "validation"]),
    ["wafer_id", "machine", "runstart"],
]
data = selected.merge(
    raw[["wafer_id", *apc_columns]],
    on="wafer_id",
    how="left",
    validate="one_to_one",
    indicator=True,
)
if not data["_merge"].eq("both").all():
    raise ValueError("Some wafers in the split manifest are missing from the raw CSV.")

data["quarter"] = pd.to_datetime(data["runstart"]).dt.to_period("Q")

groups = [data["machine"], data["quarter"]]
missing = data[apc_columns].isna()
missing_pct = missing.groupby(groups).mean() * 100
missing_pct.insert(0, "wafer_count", missing.groupby(groups).size())

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
output_path = OUTPUT_DIR / "missingness_by_machine_quarter.csv"
missing_pct.round(2).to_csv(output_path)

print(f"Analyzed {len(data):,} wafers and {len(apc_columns)} APC inputs")
print(missing_pct[["wafer_count", "POWER_TARGET_DEP1_R"]].head(8).round(2))
print(f"Saved to {output_path.relative_to(ROOT)}")