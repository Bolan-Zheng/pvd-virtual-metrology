from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

WINDOW_FILE = (
    ROOT / "results/test/five_wafer_calibration"
    / "test_window_results.csv"
)
PREDICTION_FILE = (
    ROOT / "results/test/machine_holdout_predictions.csv"
)
FEATURE_FILE = (
    ROOT / "results/test/machine_holdout_features.csv"
)
MANIFEST_FILE = ROOT / "results/data_audit/split_manifest.csv"
RAW_FILE = ROOT / "data/raw/apc_spc_AlCu_inputs_outputs.csv"

OUTPUT = (
    ROOT / "results/test/five_wafer_calibration"
    / "failure_review"
)

# Cases selected for post-hoc diagnosis, not model selection.
CASES = [
    ("machine_6", 9),
    ("machine_5", 1),
    ("machine_3", 3),
]

Y = "wiwnu_pct"


def print_table(frame, index=False):
    # Format numbers without rounding datetime columns.
    print(frame.to_string(
        index=index,
        float_format=lambda value: f"{value:.4f}",
    ))


def parse_ids(value):
    ids = str(value).split("|")
    if not ids or any(not item for item in ids):
        raise ValueError("Invalid wafer-ID list.")
    if len(ids) != len(set(ids)):
        raise ValueError("Repeated wafer IDs in a window.")
    return ids


def equipment_comparison(calibration, score):
    def grouped(frame):
        return frame.groupby("equipment").agg(
            n=("wafer_id", "size"),
            mean_wiwnu=(Y, "mean"),
            mean_rf=("rf_without", "mean"),
            mean_residual=("residual", "mean"),
        )

    cal_stats = grouped(calibration)
    score_stats = grouped(score)

    table = cal_stats.add_prefix("cal_").join(
        score_stats.add_prefix("score_"),
        how="outer",
    )

    for column in ["cal_n", "score_n"]:
        table[column] = table[column].fillna(0).astype(int)

    table["wiwnu_change_pp"] = (
        table["score_mean_wiwnu"]
        - table["cal_mean_wiwnu"]
    )
    table["residual_change_pp"] = (
        table["score_mean_residual"]
        - table["cal_mean_residual"]
    )

    # Descriptive decomposition of the overall mean shift.
    # Only calculate it if every scoring equipment group
    # is represented in the calibration sample.
    weights = score["equipment"].value_counts(normalize=True)
    represented = weights.index.isin(cal_stats.index)
    coverage = weights.loc[represented].sum()

    composition_shift = np.nan
    within_equipment_shift = np.nan

    if np.isclose(coverage, 1.0):
        reweighted_cal_mean = (
            weights
            * cal_stats["mean_wiwnu"].reindex(weights.index)
        ).sum()

        composition_shift = (
            reweighted_cal_mean - calibration[Y].mean()
        )
        within_equipment_shift = (
            score[Y].mean() - reweighted_cal_mean
        )

        total_shift = score[Y].mean() - calibration[Y].mean()
        assert np.isclose(
            total_shift,
            composition_shift + within_equipment_shift,
        )

    return (
        table,
        coverage,
        composition_shift,
        within_equipment_shift,
    )


def input_comparison(calibration, score, source, features):
    cal_values = calibration[features]
    score_values = score[features]

    # Use earlier source-machine data as the scaling reference.
    # This avoids dividing by variability estimated from only 5 wafers.
    source_iqr = (
        source[features].quantile(0.75)
        - source[features].quantile(0.25)
    )
    source_iqr = source_iqr.where(source_iqr.gt(0))

    table = pd.DataFrame({
        "cal_missing_pct": 100 * cal_values.isna().mean(),
        "score_missing_pct": 100 * score_values.isna().mean(),
        "cal_mean": cal_values.mean(),
        "score_mean": score_values.mean(),
        "source_iqr": source_iqr,
    })

    table["missing_change_pp"] = (
        table["score_missing_pct"] - table["cal_missing_pct"]
    )
    table["mean_shift_source_iqr"] = (
        table["score_mean"] - table["cal_mean"]
    ) / table["source_iqr"]

    table["abs_mean_shift_source_iqr"] = (
        table["mean_shift_source_iqr"].abs()
    )
    table["abs_missing_change_pp"] = (
        table["missing_change_pp"].abs()
    )

    return table


def plot_case(calibration, score, machine, window, destination):
    cal = calibration.sort_values("runend").copy()
    future = score.sort_values("runend").copy()

    x_cal = np.arange(len(cal))
    x_score = np.arange(len(cal), len(cal) + len(future))

    local_mean = cal[Y].mean()
    offset = cal["residual"].mean()

    fig, axes = plt.subplots(
        1, 2, figsize=(12, 4.8), layout="constrained"
    )

    axes[0].scatter(
        x_cal, cal[Y],
        color="#BD541A", label="Calibration measurements",
    )
    axes[0].scatter(
        x_score, future[Y],
        color="#196F7A", label="Scoring measurements",
    )
    axes[0].axhline(
        local_mean, color="#BD541A",
        linestyle="--", label="Calibration mean",
    )
    axes[0].axhline(
        future[Y].mean(), color="#196F7A",
        linestyle=":", label="Scoring mean",
    )
    axes[0].axhline(
        future["baseline_without"].mean(),
        color="#66717B", linestyle="-.",
        label="Source mean",
    )
    axes[0].set(
        title="Measured WIWNU and mean levels",
        ylabel="WIWNU (%)",
    )

    axes[1].scatter(
        x_cal, cal["residual"],
        color="#BD541A", label="Calibration residuals",
    )
    axes[1].scatter(
        x_score, future["residual"],
        color="#196F7A", label="Scoring residuals",
    )
    axes[1].axhline(
        offset, color="#BD541A",
        linestyle="--", label="Calibration residual mean",
    )
    axes[1].axhline(
        future["residual"].mean(),
        color="#196F7A", linestyle=":",
        label="Scoring residual mean",
    )
    axes[1].axhline(0, color="#66717B", linewidth=1)
    axes[1].set(
        title="Actual WIWNU minus unadjusted RF",
        ylabel="Residual (percentage points)",
    )

    for ax in axes:
        ax.axvline(
            len(cal) - 0.5, color="#66717B", linestyle="--"
        )
        ax.set_xlabel(
            "Recorded wafer sequence: calibration then scoring\n"
            "(spacing does not represent elapsed time)"
        )
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)

    fig.suptitle(f"{machine}, startup window {window}")
    fig.savefig(destination, dpi=200, facecolor="white")
    plt.close(fig)


def diagnose(machine, window, row, lookup, raw, manifest, feature_map):
    cal_ids = parse_ids(row["calibration_wafer_ids"])
    score_ids = parse_ids(row["score_wafer_ids"])

    calibration = lookup.loc[cal_ids].copy()
    score = lookup.loc[score_ids].copy()

    assert len(calibration) == 5
    assert set(cal_ids).isdisjoint(score_ids)
    assert set(calibration["lot"]).isdisjoint(score["lot"])
    assert calibration["machine"].eq(machine).all()
    assert score["machine"].eq(machine).all()
    assert score["runend"].gt(
        pd.Timestamp(row["calibration_ready"])
    ).all()

    for frame in (calibration, score):
        frame["residual"] = frame[Y] - frame["rf_without"]

    local_mean = calibration[Y].mean()
    offset = calibration["residual"].mean()

    local_error = score[Y] - local_mean
    corrected_error = score["residual"] - offset

    local_mae = local_error.abs().mean()
    corrected_mae = corrected_error.abs().mean()

    # Ensure we are diagnosing exactly the previously scored case.
    assert np.isclose(
        local_mae, row["local_mean_mae"],
        rtol=0, atol=1e-10,
    )
    assert np.isclose(
        corrected_mae, row["corrected_rf_mae"],
        rtol=0, atol=1e-10,
    )

    eq_table, coverage, mix_shift, within_shift = (
        equipment_comparison(calibration, score)
    )

    mean_shift = score[Y].mean() - local_mean
    residual_shift = score["residual"].mean() - offset

    local_mse = np.square(local_error).mean()
    corrected_mse = np.square(corrected_error).mean()

    summary = {
        "machine": machine,
        "window": window,
        "calibration_wafers": len(calibration),
        "score_wafers": len(score),
        "cal_mean_pct": local_mean,
        "score_mean_pct": score[Y].mean(),
        "score_minus_cal_mean_pp": mean_shift,
        "cal_std_pp": calibration[Y].std(ddof=0),
        "score_std_pp": score[Y].std(ddof=0),
        "cal_residual_mean_pp": offset,
        "score_residual_mean_pp": score["residual"].mean(),
        "residual_mean_change_pp": residual_shift,
        "source_mean_mae": (
            score[Y] - score["baseline_without"]
        ).abs().mean(),
        "raw_rf_mae": score["residual"].abs().mean(),
        "local_mean_mae": local_mae,
        "corrected_rf_mae": corrected_mae,
        "local_mse_bias_share_pct": (
            100 * mean_shift ** 2 / local_mse
            if local_mse > 0 else np.nan
        ),
        "corrected_mse_bias_share_pct": (
            100 * residual_shift ** 2 / corrected_mse
            if corrected_mse > 0 else np.nan
        ),
        "score_equipment_coverage_by_calibration": coverage,
        "equipment_composition_shift_pp": mix_shift,
        "within_equipment_shift_pp": within_shift,
    }

    features = feature_map.loc[
        feature_map["machine"].eq(machine), "feature"
    ].drop_duplicates().tolist()
    if not features:
        raise ValueError(f"No recorded RF features for {machine}")

    source_ids = manifest.loc[
        manifest["split"].isin(["train", "validation"])
        & manifest["machine"].ne(machine),
        "wafer_id",
    ]
    source = raw.loc[source_ids]

    input_table = input_comparison(
        calibration, score, source, features
    )

    case_dir = OUTPUT / f"{machine}_window_{window}"
    case_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 60}")
    print(f"{machine}, window {window}")

    print("\nCALIBRATION WAFERS")
    print_table(calibration[[
        "wafer_id", "lot", "equipment", "slot",
        "runend", Y, "rf_without", "residual",
    ]])

    print("\nERRORS AND LEVEL CHANGES")
    for key in [
        "cal_mean_pct",
        "score_mean_pct",
        "score_minus_cal_mean_pp",
        "cal_residual_mean_pp",
        "score_residual_mean_pp",
        "residual_mean_change_pp",
        "source_mean_mae",
        "raw_rf_mae",
        "local_mean_mae",
        "corrected_rf_mae",
        "local_mse_bias_share_pct",
        "corrected_mse_bias_share_pct",
    ]:
        print(f"{key}: {summary[key]:.4f}")

    print("\nEQUIPMENT COMPARISON")
    print_table(eq_table, index=True)

    print(f"\nScoring equipment coverage: {coverage:.1%}")
    if np.isclose(coverage, 1):
        print(f"Composition shift (pp): {mix_shift:+.4f}")
        print(f"Within-equipment shift (pp): {within_shift:+.4f}")
    else:
        print(
            "Some scoring equipment groups have no calibration "
            "sample; full mean-shift decomposition is unavailable."
        )

    shifted = input_table.dropna(
        subset=["abs_mean_shift_source_iqr"]
    ).sort_values(
        "abs_mean_shift_source_iqr", ascending=False
    ).head(5)

    print("\nLARGEST INPUT MEAN SHIFTS")
    print_table(shifted[[
        "cal_missing_pct", "score_missing_pct",
        "mean_shift_source_iqr",
    ]], index=True)

    missing_changed = input_table.loc[
        input_table["abs_missing_change_pp"].gt(0)
    ].sort_values(
        "abs_missing_change_pp", ascending=False
    ).head(5)

    print("\nLARGEST INPUT MISSINGNESS CHANGES")
    if missing_changed.empty:
        print("No input missingness-rate changes.")
    else:
        print_table(missing_changed[[
            "cal_missing_pct", "score_missing_pct",
            "missing_change_pp",
        ]], index=True)

    calibration.to_csv(
        case_dir / "calibration_wafers.csv", index=False
    )
    score.to_csv(case_dir / "scoring_wafers.csv", index=False)
    eq_table.to_csv(case_dir / "equipment_comparison.csv")
    input_table.to_csv(case_dir / "input_comparison.csv")
    plot_case(
        calibration, score, machine, window,
        case_dir / "failure_profile.png",
    )

    return summary


def main():
    for path in [
        WINDOW_FILE, PREDICTION_FILE, FEATURE_FILE,
        MANIFEST_FILE, RAW_FILE,
    ]:
        if not path.is_file():
            raise FileNotFoundError(path)

    windows = pd.read_csv(WINDOW_FILE)
    primary = windows.loc[
        windows["mode"].eq("immediate")
        & windows["delay_h"].eq(0)
    ].copy()

    if primary.duplicated(["machine", "window"]).any():
        raise ValueError("Duplicate primary window records.")

    predictions = pd.read_csv(
        PREDICTION_FILE,
        parse_dates=["runstart", "runend"],
    )
    raw = pd.read_csv(RAW_FILE, sep=";", skiprows=1)
    manifest = pd.read_csv(MANIFEST_FILE)
    feature_map = pd.read_csv(FEATURE_FILE)

    if predictions["wafer_id"].duplicated().any():
        raise ValueError("Duplicate prediction wafer IDs.")
    if raw["wafer_id"].duplicated().any():
        raise ValueError("Duplicate raw wafer IDs.")

    # Add only the slot and actual RF input variables to predictions.
    all_features = feature_map["feature"].drop_duplicates().tolist()
    extra_columns = [
        name for name in ["slot", *all_features]
        if name not in predictions.columns
    ]

    joined = predictions.merge(
        raw[["wafer_id", *extra_columns]],
        on="wafer_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if not joined["_merge"].eq("both").all():
        raise ValueError("Some prediction wafers were not found in raw data.")

    lookup = joined.drop(columns="_merge").set_index(
        "wafer_id", drop=False
    )
    raw_lookup = raw.set_index("wafer_id", drop=False)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("POST-HOC FAILURE REVIEW")
    print("No model fitting or changes to the reported evaluation.")
    print("Positive level change means scoring values are higher.")

    summaries = []
    for machine, window in CASES:
        selected = primary.loc[
            primary["machine"].eq(machine)
            & primary["window"].eq(window)
        ]
        if len(selected) != 1:
            raise ValueError(
                f"Expected one record for {machine}, window {window}"
            )

        summaries.append(diagnose(
            machine, window, selected.iloc[0],
            lookup, raw_lookup, manifest, feature_map,
        ))

    pd.DataFrame(summaries).to_csv(
        OUTPUT / "failure_summary.csv", index=False
    )

    print(f"\nSaved review: {OUTPUT}")
    print(
        "Input shifts and equipment-group differences are "
        "descriptive associations, not established physical causes."
    )


if __name__ == "__main__":
    main()