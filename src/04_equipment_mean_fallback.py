import json
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


root = Path(__file__).resolve().parents[1]
results = root / "results"
plan = json.loads(
    (results / "protocol" / "final_evaluation_plan.json").read_text(encoding="utf-8")
)

raw = pd.read_csv(
    root / "data" / "raw" / "apc_spc_AlCu_inputs_outputs.csv",
    sep=";",
    skiprows=1,
).set_index("wafer_id")
if not raw.index.is_unique:
    raise ValueError("The raw data contains duplicate wafer IDs.")

split = pd.read_csv(results / "data_audit" / "split_manifest.csv").set_index("wafer_id")
train = split.loc[split["split"].eq("train")]
val = split.loc[split["split"].eq("validation")]

features = plan["main_features"]
x_train = raw.loc[train.index, features]
x_val = raw.loc[val.index, features]

thickness_cols = [f"RAW_VALUE_t_{i}" for i in range(1, 18)]
thickness = raw.loc[train.index.append(val.index), thickness_cols]
wiwnu = 100 * thickness.std(axis=1, ddof=0) / thickness.mean(axis=1)
y_train = wiwnu.loc[train.index]
y_val = wiwnu.loc[val.index]

model = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    RandomForestRegressor(**plan["rf_parameters"]),
)
model.fit(x_train, y_train)
rf_pred = pd.Series(model.predict(x_val), index=val.index)

importance = pd.Series(model[-1].feature_importances_, index=features)
key_features = importance.nlargest(5).index.tolist()

# Check for missing readings before imputation.
trigger = x_val[key_features].isna().any(axis=1)
equipment_means = y_train.groupby(train["equipment"]).mean()
equipment_pred = val["equipment"].map(equipment_means)
if equipment_pred.isna().any():
    raise ValueError("Some validation wafers have no training-period equipment mean.")

fallback_pred = rf_pred.where(~trigger, equipment_pred)

rows = []
for subset, index in [
    ("all_validation", val.index),
    ("fallback_triggered", trigger[trigger].index),
]:
    if index.empty:
        continue
    for label, prediction in [
        ("random_forest", rf_pred),
        ("equipment_mean_fallback", fallback_pred),
    ]:
        rows.append({
            "subset": subset,
            "model": label,
            "wafers": len(index),
            "mae": mean_absolute_error(y_val.loc[index], prediction.loc[index]),
            "rmse": root_mean_squared_error(y_val.loc[index], prediction.loc[index]),
        })

summary = pd.DataFrame(rows)
summary.to_csv(results / "ta_followup" / "equipment_mean_fallback.csv", index=False)

print("Key inputs and their missing counts in validation:")
print(x_val[key_features].isna().sum().to_string())
print(f"\nFallback triggered: {trigger.sum()} / {len(val)} wafers")
print(summary.round(4).to_string(index=False))

errors = pd.DataFrame({
    "rf_abs_error": (y_val - rf_pred).abs(),
    "fallback_abs_error": (y_val - fallback_pred).abs(),
}).loc[trigger]

# Negative means fallback reduced the error on that wafer.
errors["change"] = errors["fallback_abs_error"] - errors["rf_abs_error"]
errors.to_csv(results / "ta_followup" / "fallback_wafer_errors.csv")

print(f"\nFallback improved: {(errors['change'] < 0).sum()} / {len(errors)}")
print(f"Fallback worsened: {(errors['change'] > 0).sum()} / {len(errors)}")
print("\n95th percentile of absolute error:")
print(errors[["rf_abs_error", "fallback_abs_error"]].quantile(0.95).round(4))