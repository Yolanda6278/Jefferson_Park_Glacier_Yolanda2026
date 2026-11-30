# ============================================================
# BCSD5 RCP-specific Climate–AAR Regression
# Regional glacier comparison (5 glaciers)
#
# Input files:
#   bcsd5_regional/bcsd5/tas_SpatialStat_mean.csv
#       No header: Year, Month, 231 model/projection columns
#   bcsd5_regional/bcsd5/COLS_SpatialStat.txt
#       231 model names, one per line, in the same order as the CSV columns
#   all_AAR.csv
#
# Four RCPs are analysed separately: RCP 2.6, 4.5, 6.0, 8.5.
# Each RCP figure contains three pooled regressions:
#   (a) May-October temperature anomaly vs AAR
#   (b) November-October temperature anomaly vs AAR
#   (c) Water-year (October-September) temperature anomaly vs AAR
#
# Temperature anomalies use one common BCSD5 baseline:
#   1991-2020 mean Water-Year temperature calculated from the
#   overall ensemble (all 231 model/projection columns).
# This common baseline is applied to every RCP-specific predictor.
#
# Notes:
# - Monthly ensemble means are calculated separately within each RCP.
# - Regression pools the five glaciers, as in the original script.
# - Figures use common x-axis limits within each predictor across
#   all four RCPs and a common y-axis range for AAR.
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress
from pathlib import Path

# ============================================================
# 1. FILE PATHS / SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
BCSD5_DIR = BASE_DIR / "bcsd5_regional" / "bcsd5"
TEMP_FILE = BCSD5_DIR / "tas_SpatialStat_mean.csv"
COLS_FILE = BCSD5_DIR / "COLS_SpatialStat.txt"
AAR_FILE = BASE_DIR / "all_AAR.csv"

OUTPUT_DIR = BASE_DIR / "output_BCSD5_4RCPs_regression"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BASELINE_START = 1991
BASELINE_END = 2020
N_MODEL_COLUMNS = 231
EXPECTED_TOTAL_COLUMNS = 233

RCP_ORDER = ["rcp26", "rcp45", "rcp60", "rcp85"]
RCP_LABELS = {
    "rcp26": "RCP 2.6",
    "rcp45": "RCP 4.5",
    "rcp60": "RCP 6.0",
    "rcp85": "RCP 8.5",
}

GLACIER_COLORS = {
    "Collier": "tab:blue",
    "Eliot": "tab:orange",
    "Hayden": "tab:green",
    "Jefferson": "tab:red",
    "Reid": "tab:purple",
}

PREDICTORS = [
    (
        "May_Oct_Temperature_Anomaly",
        "May–October temperature anomaly (°C)",
        "May–October",
    ),
    (
        "Nov_Oct_Temperature_Anomaly",
        "November–October temperature anomaly (°C)",
        "November–October",
    ),
    (
        "Water_Year_Temperature_Anomaly",
        "Water-year temperature anomaly (°C)",
        "Water year (October–September)",
    ),
]

# ============================================================
# 2. READ MODEL METADATA AND BCSD5 TEMPERATURE CSV
# ============================================================

def read_model_names(filepath):
    """Read one model/projection name per line from COLS_SpatialStat.txt."""
    names = pd.read_csv(filepath, header=None, dtype=str)[0].tolist()
    names = [str(name).strip() for name in names if str(name).strip()]

    if len(names) != N_MODEL_COLUMNS:
        raise ValueError(
            f"Expected {N_MODEL_COLUMNS} model names in {filepath}, "
            f"but found {len(names)}."
        )
    return names


def identify_rcp(model_name):
    """Identify RCP from model name suffix."""
    name = model_name.lower().strip()
    for rcp in RCP_ORDER:
        if f".{rcp}" in name:
            return rcp
    return None


def read_bcsd5_temperature(filepath, model_names):
    """Read monthly BCSD5 values and attach metadata names to model columns."""
    df = pd.read_csv(filepath, header=None)

    if df.shape[1] != EXPECTED_TOTAL_COLUMNS:
        raise ValueError(
            f"Expected {EXPECTED_TOTAL_COLUMNS} columns (Year, Month + "
            f"{N_MODEL_COLUMNS} model columns), but found {df.shape[1]} "
            f"columns in {filepath}."
        )

    if len(model_names) != df.shape[1] - 2:
        raise ValueError(
            "Number of model names does not match the temperature CSV model columns."
        )

    df = df.rename(columns={0: "Year", 1: "Month"})
    model_columns = list(df.columns[2:])

    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    df["Month"] = pd.to_numeric(df["Month"], errors="coerce")
    df[model_columns] = df[model_columns].apply(pd.to_numeric, errors="coerce")

    df = df.dropna(subset=["Year", "Month"]).copy()
    df["Year"] = df["Year"].astype(int)
    df["Month"] = df["Month"].astype(int)
    df = df[(df["Month"] >= 1) & (df["Month"] <= 12)].copy()
    df = df.sort_values(["Year", "Month"]).drop_duplicates(["Year", "Month"])

    # Map metadata model names to the corresponding CSV columns in order.
    model_name_to_column = dict(zip(model_names, model_columns))

    model_rcps = {name: identify_rcp(name) for name in model_names}
    unrecognized = [name for name, rcp in model_rcps.items() if rcp is None]
    if unrecognized:
        print("WARNING: Could not identify RCP for these model names:")
        for name in unrecognized:
            print("  ", name)

    rcp_model_names = {
        rcp: [name for name in model_names if model_rcps[name] == rcp]
        for rcp in RCP_ORDER
    }

    print("\n===== MODEL COUNTS BY RCP =====")
    for rcp in RCP_ORDER:
        print(f"{RCP_LABELS[rcp]}: {len(rcp_model_names[rcp])} models")

    # Overall ensemble mean, used only to calculate the common baseline.
    all_model_columns = model_columns
    df["Overall_Ensemble_Mean"] = df[all_model_columns].mean(axis=1, skipna=True)
    df["Overall_Ensemble_SD"] = df[all_model_columns].std(axis=1, skipna=True)
    df["Overall_Ensemble_N"] = df[all_model_columns].count(axis=1)

    # RCP-specific monthly ensemble statistics.
    for rcp in RCP_ORDER:
        names = rcp_model_names[rcp]
        columns = [model_name_to_column[name] for name in names]
        if not columns:
            raise ValueError(f"No model columns found for {RCP_LABELS[rcp]}. Check metadata.")

        df[f"{rcp}_Temperature"] = df[columns].mean(axis=1, skipna=True)
        df[f"{rcp}_Ensemble_SD"] = df[columns].std(axis=1, skipna=True)
        df[f"{rcp}_N_Members"] = df[columns].count(axis=1)

    return df, rcp_model_names


model_names = read_model_names(COLS_FILE)
climate_monthly, rcp_model_names = read_bcsd5_temperature(TEMP_FILE, model_names)

print("\n===== MONTHLY CLIMATE COVERAGE =====")
print(f"Years: {climate_monthly['Year'].min()}–{climate_monthly['Year'].max()}")
print(f"Monthly records: {len(climate_monthly)}")

climate_monthly.to_csv(
    OUTPUT_DIR / "BCSD5_monthly_temperature_all_RCPs.csv", index=False
)

# ============================================================
# 3. CALCULATE TEMPERATURE PERIODS FOR EACH ENSEMBLE
# ============================================================

def calculate_climate_periods(monthly, temperature_column, prefix):
    """Calculate calendar year, water year, Nov-Oct, and May-Oct means."""
    temp = monthly[["Year", "Month", temperature_column]].copy()
    temp = temp.rename(columns={temperature_column: "Temperature"})

    # Calendar year (Jan-Dec)
    calendar = temp.groupby("Year").agg(
        Calendar_Temperature=("Temperature", "mean"),
        Calendar_Temperature_Months=("Temperature", "count"),
    )
    calendar.loc[calendar["Calendar_Temperature_Months"] != 12,
                 "Calendar_Temperature"] = np.nan

    # Water year: October-September, labelled by ending year
    wy = temp.copy()
    wy["Water_Year"] = wy["Year"]
    wy.loc[wy["Month"] >= 10, "Water_Year"] += 1
    water_year = wy.groupby("Water_Year").agg(
        Water_Year_Temperature=("Temperature", "mean"),
        Water_Year_Temperature_Months=("Temperature", "count"),
    )
    water_year.loc[water_year["Water_Year_Temperature_Months"] != 12,
                   "Water_Year_Temperature"] = np.nan
    water_year.index.name = "Year"

    # November-October, labelled by ending year
    nov_oct = temp.copy()
    nov_oct["Nov_Oct_Year"] = nov_oct["Year"]
    nov_oct.loc[nov_oct["Month"] >= 11, "Nov_Oct_Year"] += 1
    nov_oct_period = nov_oct.groupby("Nov_Oct_Year").agg(
        Nov_Oct_Temperature=("Temperature", "mean"),
        Nov_Oct_Temperature_Months=("Temperature", "count"),
    )
    nov_oct_period.loc[nov_oct_period["Nov_Oct_Temperature_Months"] != 12,
                      "Nov_Oct_Temperature"] = np.nan
    nov_oct_period.index.name = "Year"

    # May-October (six months, same calendar year)
    may_oct = temp[temp["Month"].isin([5, 6, 7, 8, 9, 10])].groupby("Year").agg(
        May_Oct_Temperature=("Temperature", "mean"),
        May_Oct_Temperature_Months=("Temperature", "count"),
    )
    may_oct.loc[may_oct["May_Oct_Temperature_Months"] != 6,
                "May_Oct_Temperature"] = np.nan

    summary = (
        calendar.join(water_year, how="outer")
        .join(nov_oct_period, how="outer")
        .join(may_oct, how="outer")
        .sort_index()
    )
    return summary


# Period summaries for each RCP.
climate_summaries = {}
for rcp in RCP_ORDER:
    col = f"{rcp}_Temperature"
    summary = calculate_climate_periods(climate_monthly, col, rcp)
    climate_summaries[rcp] = summary

# ============================================================
# 4. COMMON TEMPERATURE ANOMALY BASELINE
#    Overall ensemble WYA mean for 1991-2020
# ============================================================

overall_periods = calculate_climate_periods(
    climate_monthly, "Overall_Ensemble_Mean", "overall"
)

common_baseline = overall_periods.loc[
    BASELINE_START:BASELINE_END, "Water_Year_Temperature"
].mean()

n_baseline_years = overall_periods.loc[
    BASELINE_START:BASELINE_END, "Water_Year_Temperature"
].count()

print("\n===== COMMON BASELINE =====")
print(
    f"Overall BCSD5 ensemble {BASELINE_START}-{BASELINE_END} "
    f"Water-Year mean = {common_baseline:.3f} °C"
)
print(f"Valid baseline water years: {n_baseline_years}")

if n_baseline_years == 0:
    raise ValueError("No valid water-year temperatures in the baseline period.")

anomaly_columns = [
    "May_Oct_Temperature",
    "Nov_Oct_Temperature",
    "Water_Year_Temperature",
]

for rcp in RCP_ORDER:
    summary = climate_summaries[rcp]
    for col in anomaly_columns:
        summary[col + "_Anomaly"] = summary[col] - common_baseline

    summary["RCP"] = rcp
    summary["RCP_Label"] = RCP_LABELS[rcp]
    summary["Common_Baseline_WYA"] = common_baseline
    climate_summaries[rcp] = summary

    summary.to_csv(OUTPUT_DIR / f"{rcp}_climate_summary.csv")

# Also save the overall baseline climate summary for documentation.
overall_periods["Common_Baseline_WYA"] = common_baseline
overall_periods.to_csv(OUTPUT_DIR / "overall_ensemble_climate_summary_baseline.csv")

# ============================================================
# 5. READ AAR DATA FOR FIVE GLACIERS
# ============================================================

aar_raw = pd.read_csv(AAR_FILE)
aar_raw.columns = aar_raw.columns.str.strip()

glacier_columns = {
    "Hayden_AAR_interp": "Hayden",
    "Collier_AAR_interp": "Collier",
    "Eliot_AAR_interp": "Eliot",
    "Reid_AAR_interp": "Reid",
    "Jefferson_AAR_interp": "Jefferson",
}

missing_aar_columns = [col for col in ["YEAR"] + list(glacier_columns.keys())
                       if col not in aar_raw.columns]
if missing_aar_columns:
    raise ValueError(f"Missing expected AAR columns: {missing_aar_columns}")

aar_raw = aar_raw[["YEAR"] + list(glacier_columns.keys())].copy()
aar_raw = aar_raw.rename(columns={"YEAR": "Year", **glacier_columns})
aar_raw["Year"] = pd.to_numeric(aar_raw["Year"], errors="coerce")
aar_raw = aar_raw.dropna(subset=["Year"]).copy()
aar_raw["Year"] = aar_raw["Year"].astype(int)

for glacier in glacier_columns.values():
    aar_raw[glacier] = pd.to_numeric(aar_raw[glacier], errors="coerce")

aar = aar_raw.melt(id_vars="Year", var_name="Glacier", value_name="AAR")
aar = aar.dropna(subset=["AAR"]).copy()

print("\n===== AAR DATA =====")
print(aar.groupby("Glacier").agg(
    N=("AAR", "count"),
    First_Year=("Year", "min"),
    Last_Year=("Year", "max"),
))

# ============================================================
# 6. MATCH AAR WITH EACH RCP CLIMATE SUMMARY
# ============================================================

matched_by_rcp = {}

for rcp in RCP_ORDER:
    summary = climate_summaries[rcp].reset_index().rename(columns={"index": "Year"})
    summary["Year"] = pd.to_numeric(summary["Year"], errors="coerce")
    summary = summary.dropna(subset=["Year"])
    summary["Year"] = summary["Year"].astype(int)

    matched = aar.merge(summary, on="Year", how="left")
    matched = matched.sort_values(["Glacier", "Year"])
    matched["RCP"] = rcp
    matched["RCP_Label"] = RCP_LABELS[rcp]

    matched_by_rcp[rcp] = matched
    matched.to_csv(OUTPUT_DIR / f"{rcp}_AAR_climate_matched.csv", index=False)

# ============================================================
# 7. DETERMINE COMMON AXIS LIMITS FOR COMPARABILITY
# ============================================================

# Common AAR axis range across all RCP figures.
all_aar = aar["AAR"].dropna()
y_min = min(0.0, all_aar.min())
y_max = max(1.0, all_aar.max())
y_padding = (y_max - y_min) * 0.04
y_limits = (y_min - y_padding, y_max + y_padding)

# Predictor-specific common x-limits across all RCPs.
x_limits = {}
for predictor, _, _ in PREDICTORS:
    values = []
    for rcp in RCP_ORDER:
        data = matched_by_rcp[rcp]
        vals = data[predictor].dropna()
        if len(vals):
            values.extend(vals.tolist())
    if values:
        xmin, xmax = min(values), max(values)
        padding = (xmax - xmin) * 0.05 if xmax != xmin else 0.5
        x_limits[predictor] = (xmin - padding, xmax + padding)
    else:
        x_limits[predictor] = None

# ============================================================
# 8. REGRESSION FUNCTION AND THREE-PANEL RCP FIGURES
# ============================================================

def regression_stats(data, predictor):
    valid = data[["Glacier", "Year", "AAR", predictor]].dropna().copy()
    if len(valid) < 3 or valid[predictor].nunique() < 2:
        return valid, None
    result = linregress(valid[predictor], valid["AAR"])
    stats = {
        "N": len(valid),
        "Slope": result.slope,
        "Intercept": result.intercept,
        "R": result.rvalue,
        "R_squared": result.rvalue ** 2,
        "p_value": result.pvalue,
        "Slope_SE": result.stderr,
        "Intercept_SE": result.intercept_stderr,
    }
    return valid, stats


all_regression_results = []

for rcp in RCP_ORDER:
    data = matched_by_rcp[rcp]
    fig, axes = plt.subplots(1, 3, figsize=(19, 6), sharey=True)
    fig.suptitle(
        f"Regional Glacier AAR vs BCSD5 Temperature — {RCP_LABELS[rcp]}",
        fontsize=17, fontweight="bold", y=1.03
    )

    for panel_index, (predictor, x_label, panel_title) in enumerate(PREDICTORS):
        ax = axes[panel_index]
        valid, stats = regression_stats(data, predictor)

        # Glacier-specific scatter points.
        for glacier, group in valid.groupby("Glacier"):
            ax.scatter(
                group[predictor],
                group["AAR"],
                s=38,
                alpha=0.68,
                edgecolors="none",
                color=GLACIER_COLORS.get(glacier, "gray"),
                label=glacier,
            )

        # Pooled regression line.
        if stats is not None:
            x_fit = np.linspace(valid[predictor].min(), valid[predictor].max(), 100)
            y_fit = stats["Slope"] * x_fit + stats["Intercept"]
            ax.plot(
                x_fit,
                y_fit,
                color="black",
                linewidth=2.4,
                label="Pooled regression",
            )

            p_text = f"{stats['p_value']:.3g}"
            if stats["p_value"] < 0.001:
                p_text = "<0.001"

            stats_text = (
                f"N = {stats['N']}\n"
                f"Slope = {stats['Slope']:.3f} AAR/°C\n"
                f"R² = {stats['R_squared']:.3f}\n"
                f"p = {p_text}"
            )

            ax.text(
                0.04, 0.96,
                stats_text,
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=10,
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.88),
            )

            result_row = {
                "RCP": rcp,
                "RCP_Label": RCP_LABELS[rcp],
                "Climate_Variable": predictor,
                "Panel": panel_title,
                **stats,
                "Number_of_Models": len(rcp_model_names[rcp]),
                "Baseline_Start": BASELINE_START,
                "Baseline_End": BASELINE_END,
                "Common_Baseline_WYA": common_baseline,
            }
            all_regression_results.append(result_row)

            print("\n============================================")
            print(f"{RCP_LABELS[rcp]} — {panel_title}")
            print("============================================")
            print(f"N: {stats['N']}")
            print(f"Slope: {stats['Slope']:.6f} AAR/°C")
            print(f"Intercept: {stats['Intercept']:.6f}")
            print(f"R²: {stats['R_squared']:.4f}")
            print(f"p-value: {stats['p_value']:.6g}")

        else:
            ax.text(
                0.5, 0.5,
                "Insufficient data\nfor regression",
                transform=ax.transAxes,
                ha="center",
                va="center",
            )

        ax.set_title(f"({chr(97 + panel_index)}) {panel_title}", fontsize=13, fontweight="bold")
        ax.set_xlabel(x_label, fontsize=11)
        ax.set_ylabel("AAR", fontsize=11)
        ax.grid(alpha=0.28)

        if x_limits[predictor] is not None:
            ax.set_xlim(x_limits[predictor])
        ax.set_ylim(y_limits)

        # Put legend on the first panel only to reduce clutter.
        if panel_index == 0:
            ax.legend(loc="best", fontsize=8.5, frameon=True)

    plt.tight_layout()
    figure_path = OUTPUT_DIR / f"{rcp}_AAR_temperature_regression_3panels.png"
    plt.savefig(figure_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print(f"Saved figure: {figure_path}")

# ============================================================
# 9. SAVE REGRESSION RESULTS AND SUMMARY TABLES
# ============================================================

results_df = pd.DataFrame(all_regression_results)
results_df.to_csv(OUTPUT_DIR / "BCSD5_RCP_regression_results_all.csv", index=False)

# Wide summary table: one row per RCP, with three predictors' statistics.
if not results_df.empty:
    summary_rows = []
    for rcp in RCP_ORDER:
        row = {"RCP": rcp, "RCP_Label": RCP_LABELS[rcp],
               "Number_of_Models": len(rcp_model_names[rcp])}
        rcp_results = results_df[results_df["RCP"] == rcp]
        for _, result in rcp_results.iterrows():
            prefix = result["Panel"].replace(" ", "_").replace("–", "-")
            for metric in ["N", "Slope", "R_squared", "p_value"]:
                row[f"{prefix}_{metric}"] = result[metric]
        summary_rows.append(row)
    pd.DataFrame(summary_rows).to_csv(
        OUTPUT_DIR / "BCSD5_RCP_regression_results_summary_wide.csv", index=False
    )

# Save model list grouped by RCP for auditability.
model_list_rows = []
for rcp in RCP_ORDER:
    for model in rcp_model_names[rcp]:
        model_list_rows.append({"RCP": rcp, "RCP_Label": RCP_LABELS[rcp], "Model": model})
pd.DataFrame(model_list_rows).to_csv(
    OUTPUT_DIR / "BCSD5_models_by_RCP.csv", index=False
)

print("\n===== FINAL RCP REGRESSION RESULTS =====")
print(results_df.to_string(index=False))
print("\nAnalysis complete!")
print(f"Outputs saved to: {OUTPUT_DIR}")
