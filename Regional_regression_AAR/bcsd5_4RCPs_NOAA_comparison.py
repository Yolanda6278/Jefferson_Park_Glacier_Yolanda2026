# ============================================================
# NOAA RECTANGLE vs BCSD5 RCP-SPECIFIC COMPARISON
# Period: 1950-1999
# BCSD5 is mean-bias calibrated to the NOAA 1950-1999 baseline.
#
# For each RCP (2.6, 4.5, 6.0, 8.5), compare NOAA regional
# rectangle observations with the RCP-specific BCSD5 ensemble mean.
#
# Periods:
# 1. May-October
# 2. November-October
# 3. Water Year (October-September)
#
# Outputs:
# - 4 RCP folders
# - Per RCP and temperature period:
#     timeseries, scatter, difference plots
# - RCP-specific matched data
# - RCP-specific model lists
# - RCP-specific comparison summary
# - Combined summary CSV
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from scipy.stats import linregress
from sklearn.metrics import mean_absolute_error, mean_squared_error
import statsmodels.formula.api as smf
from pathlib import Path


# ============================================================
# 1. FILE PATHS
# ============================================================

BASE_DIR = Path(__file__).parent

TEMP_MEAN_FILE = (
    BASE_DIR / "bcsd5_regional" / "bcsd5" /
    "tas_SpatialStat_mean.csv"
)

TEMP_STDEV_FILE = (
    BASE_DIR / "bcsd5_regional" / "bcsd5" /
    "tas_SpatialStat_stdev.csv"
)

COLS_FILE = (
    BASE_DIR / "bcsd5_regional" / "bcsd5" /
    "COLS_SpatialStat.txt"
)

NOAA_FILES = {
    "May-October": "May_October_6month_temp_ave_1895_2026(F).txt",
    "November-October": "northern_cascades_Nov_Oct_12month_temp_1895_2026(F).txt",
    "Water Year": "Oct_Sep_12month_temp(F)_1895_2026.txt",
}

OUTPUT_DIR = BASE_DIR / "output_BCSD5_4RCPs_NOAA_comparison"
OUTPUT_DIR.mkdir(exist_ok=True)


# ============================================================
# 2. SETTINGS
# ============================================================

START_YEAR = 1950
END_YEAR = 1999

RCP_MAP = {
    "rcp26": "RCP 2.6",
    "rcp45": "RCP 4.5",
    "rcp60": "RCP 6.0",
    "rcp85": "RCP 8.5",
}

# Consistent colors across ALL RCP figures (RCP is identified by title, not color)
NOAA_COLOR = "#4C8CCB"       # blue
BCSD5_COLOR = "#FF8C00"      # orange
DIFFERENCE_COLOR = "#7FAED6" # light blue
REGRESSION_COLOR = "black"
ONE_TO_ONE_COLOR = "grey"
MEAN_BIAS_COLOR = "red"


# ============================================================
# 3. READ MODEL METADATA
# ============================================================

# Read COLS_SpatialStat.txt as one model name per line
model_names = [
    line.strip()
    for line in COLS_FILE.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

if len(model_names) != 231:
    raise ValueError(
        f"Expected 231 model names in {COLS_FILE}, "
        f"but found {len(model_names)}."
    )

rcp_model_dict = {}

for rcp_key in RCP_MAP:
    rcp_model_dict[rcp_key] = [
        name for name in model_names
        if f".{rcp_key}" in name.lower()
    ]

# Ensure all models are assigned to an RCP
assigned_models = sum(len(v) for v in rcp_model_dict.values())

if assigned_models != len(model_names):
    unmatched = [
        name for name in model_names
        if not any(f".{rcp}" in name.lower() for rcp in RCP_MAP)
    ]
    raise ValueError(
        "Some model names could not be assigned to an RCP. "
        f"Unmatched examples: {unmatched[:10]}"
    )

print("\nModels per RCP:")
for rcp, models in rcp_model_dict.items():
    print(f"{RCP_MAP[rcp]}: {len(models)} models")


# ============================================================
# 4. READ BCSD5 SPATIALSTAT FILES
# ============================================================

def read_bcsd5_file(filepath, value_name):
    """
    File format:
      Column 1: Year
      Column 2: Month
      Columns 3 onward: 231 model values

    Model columns are mapped in order using COLS_SpatialStat.txt.
    """
    df = pd.read_csv(filepath, header=None)

    if df.shape[1] != 233:
        raise ValueError(
            f"Expected 233 columns (Year, Month + 231 models) "
            f"in {filepath}; found {df.shape[1]}."
        )

    df.iloc[:, 0] = pd.to_numeric(df.iloc[:, 0], errors="coerce")
    df.iloc[:, 1] = pd.to_numeric(df.iloc[:, 1], errors="coerce")

    model_values = df.iloc[:, 2:].apply(
        pd.to_numeric, errors="coerce"
    )

    df = df.loc[
        df.iloc[:, 0].notna() & df.iloc[:, 1].notna()
    ].copy()
    model_values = model_values.loc[df.index]

    df["Year"] = df.iloc[:, 0].astype(int)
    df["Month"] = df.iloc[:, 1].astype(int)

    # Assign the model names to data columns
    model_values.columns = model_names

    result = pd.concat(
        [df[["Year", "Month"]], model_values],
        axis=1
    )

    result = result[
        (result["Year"] >= START_YEAR - 1) &
        (result["Year"] <= END_YEAR)
    ].copy()

    return result


bcsd5_mean_all = read_bcsd5_file(
    TEMP_MEAN_FILE, "Temperature"
)

bcsd5_stdev_all = read_bcsd5_file(
    TEMP_STDEV_FILE, "Spatial_Stdev"
)


# ============================================================
# 5. CREATE RCP-SPECIFIC MONTHLY ENSEMBLE MEANS
# ============================================================

def calculate_rcp_monthly(data, rcp_key):
    models = rcp_model_dict[rcp_key]

    if len(models) == 0:
        raise ValueError(f"No models found for {rcp_key}")

    monthly = data[["Year", "Month"]].copy()
    monthly["Temperature"] = data[models].mean(axis=1, skipna=True)
    monthly["N_models_available"] = data[models].count(axis=1)

    return monthly


rcp_monthly = {
    rcp: calculate_rcp_monthly(bcsd5_mean_all, rcp)
    for rcp in RCP_MAP
}

# For the stdev file, average the model-specific spatial SD values
# within each RCP for each month. This is a descriptive spatial
# variability summary, not the spread between climate models.
rcp_spatial_sd_monthly = {
    rcp: calculate_rcp_monthly(bcsd5_stdev_all, rcp)
    for rcp in RCP_MAP
}


# ============================================================
# 6. READ NOAA DATA
# ============================================================

def read_noaa_file(filepath):
    """
    NOAA files contain metadata/comment lines followed by Date,Value.
    Date format is YYYYMM; Value is Fahrenheit.
    """
    df = pd.read_csv(
        filepath,
        skiprows=3,
        sep=",",
        header=None
    ).iloc[:, :2].copy()

    df.columns = ["Date", "Value"]
    df["Date"] = df["Date"].astype(str).str.strip()
    df["Year"] = pd.to_numeric(df["Date"].str[:4], errors="coerce")
    df["Value"] = pd.to_numeric(df["Value"], errors="coerce")

    df["Temperature_C"] = (df["Value"] - 32) / 1.8

    df = df.dropna(subset=["Year", "Temperature_C"])
    df["Year"] = df["Year"].astype(int)

    return df[
        (df["Year"] >= START_YEAR) &
        (df["Year"] <= END_YEAR)
    ].copy()


# ============================================================
# 7. CALCULATE BCSD5 PERIOD MEANS
# ============================================================

def calculate_bcsd5_period(data, period_name):
    """
    Calculate annual/seasonal temperature for a period.
    Complete monthly coverage is required for 12-month periods.
    May-Oct also requires all 6 months.
    """
    temp = data.copy()

    if period_name == "May-October":
        months = [5, 6, 7, 8, 9, 10]
        grouped = (
            temp[temp["Month"].isin(months)]
            .groupby("Year")["Temperature"]
        )
        result = grouped.mean()
        month_count = grouped.count()
        result = result[month_count == 6]

    elif period_name == "November-October":
        temp["ClimateYear"] = temp["Year"]
        temp.loc[temp["Month"].isin([11, 12]), "ClimateYear"] += 1

        months = list(range(1, 11)) + [11, 12]
        grouped = (
            temp[temp["Month"].isin(months)]
            .groupby("ClimateYear")["Temperature"]
        )
        result = grouped.mean()
        month_count = grouped.count()
        result = result[month_count == 12]
        result.index.name = "Year"

    elif period_name == "Water Year":
        temp["ClimateYear"] = temp["Year"]
        temp.loc[temp["Month"].isin([10, 11, 12]), "ClimateYear"] += 1

        months = list(range(1, 10)) + [10, 11, 12]
        grouped = (
            temp[temp["Month"].isin(months)]
            .groupby("ClimateYear")["Temperature"]
        )
        result = grouped.mean()
        month_count = grouped.count()
        result = result[month_count == 12]
        result.index.name = "Year"

    else:
        raise ValueError(f"Unknown period: {period_name}")

    result = result.reset_index()
    result.columns = ["Year", "BCSD5_C"]
    return result


# ============================================================
# 8. CALCULATE NOAA PERIOD DATA
# ============================================================

def calculate_noaa_period(noaa_data):
    result = noaa_data[["Year", "Temperature_C"]].copy()
    result.columns = ["Year", "Rectangle_C"]
    return result


# ============================================================
# 9. STATISTICS
# ============================================================

def calculate_trend(data, column):
    reg = linregress(data["Year"], data[column])
    return {
        "Slope_C_per_decade": reg.slope * 10,
        "Intercept": reg.intercept,
        "R_squared": reg.rvalue ** 2,
        "P_value": reg.pvalue,
        "Std_error_C_per_decade": reg.stderr * 10,
    }


def trend_difference_test(data):
    long_data = pd.DataFrame({
        "Year": np.concatenate([data["Year"].values, data["Year"].values]),
        "Temperature": np.concatenate([
            data["Rectangle_C"].values,
            data["BCSD5_C"].values
        ]),
        "Dataset": ["Rectangle"] * len(data) + ["BCSD5"] * len(data)
    })

    model = smf.ols("Temperature ~ Year * Dataset", data=long_data).fit()
    interaction_terms = [
        term for term in model.params.index
        if "Year:Dataset" in term
    ]

    if interaction_terms:
        term = interaction_terms[0]
        slope_difference = model.params[term]
        p_interaction = model.pvalues[term]
    else:
        slope_difference = np.nan
        p_interaction = np.nan

    return {
        "Slope_difference_C_per_decade": slope_difference * 10,
        "Trend_difference_p": p_interaction,
        "Interaction_model_R_squared": model.rsquared,
    }


def calculate_comparison_statistics(data):
    rectangle = data["Rectangle_C"]
    bcsd5 = data["BCSD5_C"]
    difference = rectangle - bcsd5

    corr = linregress(rectangle, bcsd5)

    return {
        "N": len(data),
        "Correlation_r": corr.rvalue,
        "Correlation_p": corr.pvalue,
        "Scatter_R_squared": corr.rvalue ** 2,
        "Mean_bias_NOAA_minus_BCSD5_C": difference.mean(),
        "MAE_C": mean_absolute_error(bcsd5, rectangle),
        "RMSE_C": np.sqrt(mean_squared_error(bcsd5, rectangle)),
        "Difference_std_C": difference.std(),
    }


# ============================================================
# 10. PLOTTING FUNCTIONS
# ============================================================

def plot_timeseries(data, period_name, rcp_key, stats, rect_trend, bcsd5_trend, outdir):
    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(
        data["Year"], data["Rectangle_anomaly"],
        color=NOAA_COLOR, marker="o", markersize=3,
        linewidth=1.7, label="NOAA rectangle"
    )
    ax.plot(
        data["Year"], data["BCSD5_anomaly"],
        color=BCSD5_COLOR, marker="o", markersize=3,
        linewidth=1.7, label=f"BCSD5 {RCP_MAP[rcp_key]}"
    )

    x = data["Year"]
    rect_reg = linregress(x, data["Rectangle_anomaly"])
    bcsd_reg = linregress(x, data["BCSD5_anomaly"])

    ax.plot(
        x, rect_reg.intercept + rect_reg.slope * x,
        color=NOAA_COLOR, linestyle="--", linewidth=2
    )
    ax.plot(
        x, bcsd_reg.intercept + bcsd_reg.slope * x,
        color=BCSD5_COLOR, linestyle="--", linewidth=2
    )

    ax.axhline(0, color="black", linestyle=":", linewidth=1)
    ax.set_title(
        f"{RCP_MAP[rcp_key]}: NOAA Rectangle vs BCSD5\n"
        f"{period_name} ({START_YEAR}-{END_YEAR})",
        fontsize=13, fontweight="bold"
    )
    ax.set_xlabel("Year")
    ax.set_ylabel("Temperature anomaly (°C)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    stat_text = (
        f"NOAA trend = {rect_trend['Slope_C_per_decade']:.3f} °C/decade\n"
        f"BCSD5 trend = {bcsd5_trend['Slope_C_per_decade']:.3f} °C/decade\n"
        f"Trend difference p = {stats['Trend_difference_p']:.3g}\n"
        f"r = {stats['Correlation_r']:.3f}, p = {stats['Correlation_p']:.3g}"
    )
    ax.text(
        0.98, 0.03, stat_text, transform=ax.transAxes,
        ha="right", va="bottom", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85)
    )

    plt.tight_layout()
    plt.savefig(
        outdir / f"{period_name.replace('-', '_')}_timeseries.png",
        dpi=300, bbox_inches="tight"
    )
    plt.close()


def plot_scatter(data, period_name, rcp_key, stats, outdir):
    fig, ax = plt.subplots(figsize=(7, 7))

    x_anom = data["Rectangle_anomaly"]
    y_anom = data["BCSD5_anomaly"]
    ax.scatter(x_anom, y_anom, s=45, color=NOAA_COLOR,
               alpha=0.7, edgecolors="none")

    reg = linregress(x_anom, y_anom)
    xx = np.linspace(x_anom.min(), x_anom.max(), 100)
    ax.plot(xx, reg.intercept + reg.slope * xx,
            color=REGRESSION_COLOR, linewidth=2,
            label="Linear regression")

    lower = min(x_anom.min(), y_anom.min())
    upper = max(x_anom.max(), y_anom.max())
    ax.plot([lower, upper], [lower, upper], linestyle="--",
            color=ONE_TO_ONE_COLOR, linewidth=1.5, label="1:1 line")

    stat_text = (
        f"N = {stats['N']}\n"
        f"r = {stats['Correlation_r']:.3f}\n"
        f"R² = {stats['Scatter_R_squared']:.3f}\n"
        f"p = {stats['Correlation_p']:.3g}\n"
        f"RMSE = {stats['RMSE_C']:.2f} °C"
    )
    ax.text(0.03, 0.97, stat_text, transform=ax.transAxes,
            va="top", ha="left", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.85))

    ax.set_title(f"{RCP_MAP[rcp_key]}: {period_name}", fontsize=13, fontweight="bold")
    ax.set_xlabel("NOAA temperature anomaly (°C)")
    ax.set_ylabel(f"Calibrated BCSD5 {RCP_MAP[rcp_key]} temperature anomaly (°C)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(outdir / f"{period_name.replace('-', '_')}_scatter.png",
                dpi=300, bbox_inches="tight")
    plt.close()


def plot_difference(data, period_name, rcp_key, outdir):
    fig, ax = plt.subplots(figsize=(12, 5))

    ax.scatter(
        data["Year"], data["Difference"],
        color=DIFFERENCE_COLOR, alpha=0.7, s=35, edgecolors="none"
    )
    ax.plot(
        data["Year"], data["Difference"],
        color=DIFFERENCE_COLOR, alpha=0.5, linewidth=1
    )
    ax.axhline(0, color="black", linestyle="--", linewidth=1)

    mean_bias = data["Difference"].mean()
    ax.axhline(
        mean_bias, color=MEAN_BIAS_COLOR, linestyle=":",
        linewidth=2, label=f"Mean bias = {mean_bias:.2f} °C"
    )

    ax.set_title(
        f"{RCP_MAP[rcp_key]}: NOAA Rectangle - BCSD5\n{period_name}",
        fontsize=13, fontweight="bold"
    )
    ax.set_xlabel("Year")
    ax.set_ylabel("Temperature difference (°C)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig(
        outdir / f"{period_name.replace('-', '_')}_difference.png",
        dpi=300, bbox_inches="tight"
    )
    plt.close()



def plot_composite_3panel(data, period_name, rcp_key, stats,
                          rect_trend, bcsd5_trend, outdir):
    """Create one combined figure: timeseries, scatter, and difference panels."""

    fig = plt.figure(figsize=(17, 10))
    gs = fig.add_gridspec(
        2, 2,
        width_ratios=[1.45, 1.0],
        height_ratios=[1.0, 0.78],
        hspace=0.28, wspace=0.18
    )

    ax_ts = fig.add_subplot(gs[0, 0])
    ax_diff = fig.add_subplot(gs[1, 0])
    ax_scatter = fig.add_subplot(gs[:, 1])

    # ---------------- Timeseries panel ----------------
    ax_ts.plot(
        data["Year"], data["Rectangle_anomaly"],
        color=NOAA_COLOR, marker="o", markersize=3,
        linewidth=1.7, label="NOAA observation"
    )
    ax_ts.plot(
        data["Year"], data["BCSD5_anomaly"],
        color=BCSD5_COLOR, marker="o", markersize=3,
        linewidth=1.7, label=f"BCSD5 {RCP_MAP[rcp_key]}"
    )

    years = data["Year"]
    noaa_reg = linregress(years, data["Rectangle_anomaly"])
    bcsd_reg = linregress(years, data["BCSD5_anomaly"])

    ax_ts.plot(
        years, noaa_reg.intercept + noaa_reg.slope * years,
        color=NOAA_COLOR, linestyle="--", linewidth=2,
        label=f"NOAA linear trend ({rect_trend['Slope_C_per_decade']:.2f} °C/decade)"
    )
    ax_ts.plot(
        years, bcsd_reg.intercept + bcsd_reg.slope * years,
        color=BCSD5_COLOR, linestyle="--", linewidth=2,
        label=f"BCSD5 ensemble mean trend ({bcsd5_trend['Slope_C_per_decade']:.2f} °C/decade)"
    )

    ax_ts.axhline(0, color="grey", linestyle="--", linewidth=1)
    ax_ts.set_title("Temperature anomalies", fontweight="bold")
    ax_ts.set_xlabel("Year")
    ax_ts.set_ylabel("Temperature anomaly (°C)")
    ax_ts.grid(True, alpha=0.3)
    ax_ts.legend(loc="upper left", fontsize=9, framealpha=0.9)

    trend_text = (
        f"NOAA: {rect_trend['Slope_C_per_decade']:.3f} °C/decade\n"
        f"BCSD5: {bcsd5_trend['Slope_C_per_decade']:.3f} °C/decade\n"
        f"Trend difference p = {stats['Trend_difference_p']:.3g}"
    )
    ax_ts.text(
        0.98, 0.97, trend_text, transform=ax_ts.transAxes,
        ha="right", va="top", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                  edgecolor="grey", alpha=0.9)
    )

    corr_text = (
        f"Correlation (r): {stats['Correlation_r']:.3f}\n"
        f"R²: {stats['Scatter_R_squared']:.3f}\n"
        f"Correlation p-value: {stats['Correlation_p']:.4g}"
    )
    ax_ts.text(
        0.98, 0.03, corr_text, transform=ax_ts.transAxes,
        ha="right", va="bottom", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                  edgecolor="grey", alpha=0.9)
    )

    # ---------------- Scatter panel ----------------
    # Scatter plot uses anomalies relative to the shared NOAA 1950-1999 baseline
    x_anom = data["Rectangle_anomaly"]
    y_anom = data["BCSD5_anomaly"]

    ax_scatter.scatter(
        x_anom, y_anom,
        s=45, color=NOAA_COLOR, alpha=0.7, edgecolors="none"
    )
    reg = linregress(x_anom, y_anom)
    xx = np.linspace(x_anom.min(), x_anom.max(), 100)
    ax_scatter.plot(
        xx, reg.intercept + reg.slope * xx,
        color=REGRESSION_COLOR, linewidth=2, label="Linear regression"
    )

    lower = min(x_anom.min(), y_anom.min())
    upper = max(x_anom.max(), y_anom.max())
    ax_scatter.plot(
        [lower, upper], [lower, upper],
        linestyle="--", color=ONE_TO_ONE_COLOR,
        linewidth=1.5, label="1:1 line"
    )

    scatter_text = (
        f"N = {stats['N']}\n"
        f"r = {stats['Correlation_r']:.3f}\n"
        f"R² = {stats['Scatter_R_squared']:.3f}\n"
        f"p = {stats['Correlation_p']:.3g}\n"
        f"RMSE = {stats['RMSE_C']:.2f} °C"
    )
    ax_scatter.text(
        0.03, 0.97, scatter_text, transform=ax_scatter.transAxes,
        va="top", ha="left", fontsize=10,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                  edgecolor="grey", alpha=0.9)
    )
    ax_scatter.set_title("NOAA rectangle vs BCSD5", fontweight="bold")
    ax_scatter.set_xlabel("NOAA temperature anomaly (°C)")
    ax_scatter.set_ylabel(f"Calibrated BCSD5 {RCP_MAP[rcp_key]} temperature anomaly (°C)")
    ax_scatter.grid(True, alpha=0.3)
    ax_scatter.legend(loc="center right", fontsize=9, framealpha=0.9)

    # ---------------- Difference panel ----------------
    difference = data["Rectangle_C"] - data["BCSD5_C"]
    mean_bias = difference.mean()
    ax_diff.plot(
        data["Year"], difference,
        color=DIFFERENCE_COLOR, alpha=0.65, linewidth=1
    )
    ax_diff.scatter(
        data["Year"], difference,
        color=DIFFERENCE_COLOR, alpha=0.75, s=35, edgecolors="none",
        label="Temperature difference"
    )
    ax_diff.axhline(0, color="grey", linestyle="--", linewidth=1)
    ax_diff.axhline(
        mean_bias, color=MEAN_BIAS_COLOR, linestyle=":",
        linewidth=2, label=f"Mean bias = {mean_bias:.2f} °C"
    )
    ax_diff.set_title("Temperature difference (NOAA − BCSD5)", fontweight="bold")
    ax_diff.set_xlabel("Year")
    ax_diff.set_ylabel("Temperature difference (°C)")
    ax_diff.grid(True, alpha=0.3)
    ax_diff.legend(loc="upper left", fontsize=9, framealpha=0.9)

    fig.suptitle(
        f"{RCP_MAP[rcp_key]} | {period_name} | NOAA {START_YEAR}–{END_YEAR} Baseline",
        fontsize=17, fontweight="bold", y=0.98
    )

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    outdir.mkdir(parents=True, exist_ok=True)
    fname = f"{rcp_key}_{period_name.replace('-', '_').replace(' ', '_')}_3panel.png"
    fig.savefig(outdir / fname, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_water_year_4panel(all_data, outdir):
    """Plot the Water Year temperature-anomaly time series for all four RCPs."""

    rcp_order = ["rcp26", "rcp45", "rcp60", "rcp85"]
    rcp_titles = {"rcp26": "RCP 2.6", "rcp45": "RCP 4.5",
                  "rcp60": "RCP 6.0", "rcp85": "RCP 8.5"}

    water_year_data = {
        rcp: all_data[
            (all_data["RCP_key"] == rcp) &
            (all_data["Period"] == "Water Year")
        ].sort_values("Year")
        for rcp in rcp_order
    }

    if any(df.empty for df in water_year_data.values()):
        missing = [rcp_titles[r] for r, df in water_year_data.items() if df.empty]
        print(f"Skipping Water Year 4-panel figure; missing data for: {missing}")
        return

    fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharex=True, sharey=True)
    axes = axes.flatten()

    for ax, rcp in zip(axes, rcp_order):
        data = water_year_data[rcp]
        years = data["Year"]

        ax.plot(years, data["Rectangle_anomaly"],
                color=NOAA_COLOR, marker="o", markersize=3,
                linewidth=1.5, label="NOAA observation")
        ax.plot(years, data["BCSD5_anomaly"],
                color=BCSD5_COLOR, marker="o", markersize=3,
                linewidth=1.5, label=f"BCSD5 {rcp_titles[rcp]}")

        noaa_reg = linregress(years, data["Rectangle_anomaly"])
        bcsd_reg = linregress(years, data["BCSD5_anomaly"])

        # Relationship between NOAA and calibrated BCSD5 anomalies
        comparison_reg = linregress(
            data["Rectangle_anomaly"],
            data["BCSD5_anomaly"]
        )
        correlation_text = (
            f"N = {len(data)}\n"
            f"r = {comparison_reg.rvalue:.3f}\n"
            f"R² = {comparison_reg.rvalue ** 2:.3f}\n"
            f"p = {comparison_reg.pvalue:.3g}"
        )
        ax.text(
            0.98, 0.97, correlation_text,
            transform=ax.transAxes,
            ha="right", va="top", fontsize=9,
            bbox=dict(
                boxstyle="round,pad=0.3",
                facecolor="white", edgecolor="grey", alpha=0.9
            )
        )

        ax.plot(years, noaa_reg.intercept + noaa_reg.slope * years,
                color=NOAA_COLOR, linestyle="--", linewidth=1.8,
                label=f"NOAA trend ({noaa_reg.slope * 10:.2f} °C/decade)")
        ax.plot(years, bcsd_reg.intercept + bcsd_reg.slope * years,
                color=BCSD5_COLOR, linestyle="--", linewidth=1.8,
                label=f"BCSD5 trend ({bcsd_reg.slope * 10:.2f} °C/decade)")

        ax.axhline(0, color="grey", linestyle="--", linewidth=0.9)
        ax.set_title(rcp_titles[rcp], fontsize=13, fontweight="bold")
        ax.set_xlabel("Year")
        ax.set_ylabel("Temperature anomaly (°C)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=8, framealpha=0.9)

    fig.suptitle(
        f"Water Year | NOAA {START_YEAR}–{END_YEAR} Baseline",
        fontsize=17, fontweight="bold", y=0.99
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / "Water_Year_4RCPs_NOAA_1950_1999_Baseline.png",
                dpi=300, bbox_inches="tight")
    plt.close(fig)



def plot_water_year_scatter_4panel(all_data, outdir):
    """Create a 2x2 scatter-plot comparison of NOAA and calibrated BCSD5 Water Year anomalies."""

    rcp_order = ["rcp26", "rcp45", "rcp60", "rcp85"]
    rcp_titles = {
        "rcp26": "RCP 2.6", "rcp45": "RCP 4.5",
        "rcp60": "RCP 6.0", "rcp85": "RCP 8.5"
    }

    water_year_data = {
        rcp: all_data[
            (all_data["RCP_key"] == rcp) &
            (all_data["Period"] == "Water Year")
        ].dropna(subset=["Rectangle_anomaly", "BCSD5_anomaly"]).sort_values("Year")
        for rcp in rcp_order
    }

    if any(df.empty for df in water_year_data.values()):
        missing = [rcp_titles[r] for r, df in water_year_data.items() if df.empty]
        print(f"Skipping Water Year scatter 4-panel figure; missing data for: {missing}")
        return

    # Use common axis limits across all four panels for direct visual comparison.
    all_x = pd.concat([df["Rectangle_anomaly"] for df in water_year_data.values()])
    all_y = pd.concat([df["BCSD5_anomaly"] for df in water_year_data.values()])
    lower = min(all_x.min(), all_y.min())
    upper = max(all_x.max(), all_y.max())
    padding = (upper - lower) * 0.06 if upper > lower else 0.1
    axis_min, axis_max = lower - padding, upper + padding

    fig, axes = plt.subplots(2, 2, figsize=(13, 11), sharex=True, sharey=True)
    axes = axes.flatten()

    for ax, rcp in zip(axes, rcp_order):
        data = water_year_data[rcp]
        x = data["Rectangle_anomaly"]
        y = data["BCSD5_anomaly"]

        ax.scatter(
            x, y, s=45, color=NOAA_COLOR, alpha=0.7, edgecolors="none"
        )

        comparison_reg = linregress(x, y)
        xx = np.linspace(axis_min, axis_max, 100)
        ax.plot(
            xx,
            comparison_reg.intercept + comparison_reg.slope * xx,
            color=REGRESSION_COLOR, linewidth=2, label="Linear regression"
        )
        ax.plot(
            [axis_min, axis_max], [axis_min, axis_max],
            linestyle="--", color=ONE_TO_ONE_COLOR,
            linewidth=1.5, label="1:1 line"
        )

        # Correlation statistics; N is intentionally omitted.
        stat_text = (
            f"r = {comparison_reg.rvalue:.3f}\n"
            f"R² = {comparison_reg.rvalue ** 2:.3f}\n"
            f"p = {comparison_reg.pvalue:.3g}"
        )
        ax.text(
            0.03, 0.97, stat_text, transform=ax.transAxes,
            va="top", ha="left", fontsize=10,
            bbox=dict(
                boxstyle="round,pad=0.3", facecolor="white",
                edgecolor="grey", alpha=0.9
            )
        )

        ax.set_title(rcp_titles[rcp], fontsize=13, fontweight="bold")
        ax.set_xlim(axis_min, axis_max)
        ax.set_ylim(axis_min, axis_max)
        ax.set_xlabel("NOAA temperature anomaly (°C)")
        ax.set_ylabel(
            f"Calibrated BCSD5 {rcp_titles[rcp]} temperature anomaly (°C)"
        )
        ax.grid(True, alpha=0.3)
        ax.legend(loc="center right", fontsize=8, framealpha=0.9)

    fig.suptitle(
        f"Water Year | NOAA {START_YEAR}–{END_YEAR} Baseline",
        fontsize=17, fontweight="bold", y=0.99
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        outdir / "Water_Year_4RCPs_NOAA_BCSD5_anomaly_scatter_4panel.png",
        dpi=300, bbox_inches="tight"
    )
    plt.close(fig)


# ============================================================
# 11. MAIN ANALYSIS
# ============================================================

periods = ["May-October", "November-October", "Water Year"]
all_results = []
all_matched_data = []

# Read NOAA datasets once
noaa_period_data = {}
for period in periods:
    noaa_file = BASE_DIR / NOAA_FILES[period]
    noaa_raw = read_noaa_file(noaa_file)
    noaa_period_data[period] = calculate_noaa_period(noaa_raw)


for rcp_key, rcp_label in RCP_MAP.items():

    print("\\n" + "=" * 70)
    print(f"Processing {rcp_label} ({len(rcp_model_dict[rcp_key])} models)")
    print("=" * 70)

    rcp_outdir = OUTPUT_DIR / rcp_key
    rcp_outdir.mkdir(exist_ok=True)

    # Save model list for this RCP
    pd.DataFrame({
        "RCP": rcp_label,
        "Model": rcp_model_dict[rcp_key]
    }).to_csv(rcp_outdir / f"{rcp_key}_models.csv", index=False)

    # Save monthly ensemble temperature and model availability
    monthly = rcp_monthly[rcp_key].copy()
    monthly.to_csv(
        rcp_outdir / f"{rcp_key}_monthly_ensemble_temperature.csv",
        index=False
    )

    # Save monthly mean spatial SD summary (if available)
    rcp_spatial_sd_monthly[rcp_key].to_csv(
        rcp_outdir / f"{rcp_key}_monthly_spatial_SD_summary.csv",
        index=False
    )

    for period_name in periods:

        print(f"\\n-- {period_name} --")

        rectangle_data = noaa_period_data[period_name]
        bcsd5_data = calculate_bcsd5_period(monthly, period_name)

        matched = pd.merge(
            rectangle_data, bcsd5_data,
            on="Year", how="inner"
        )
        matched = matched[
            (matched["Year"] >= START_YEAR) &
            (matched["Year"] <= END_YEAR)
        ].dropna().sort_values("Year").copy()

        if len(matched) == 0:
            print(f"No matched records for {rcp_key} / {period_name}")
            continue

        # ========================================================
        # CALIBRATE BCSD5 TO THE NOAA 1950-1999 BASELINE
        # ========================================================
        # Use the same matched years for both datasets so that the
        # calibration is based on directly comparable observations.
        # Calibration is performed separately for each RCP and period.

        # Preserve the uncalibrated BCSD5 ensemble mean
        matched["BCSD5_raw_C"] = matched["BCSD5_C"]

        # Calculate the 1950-1999 baseline means over matched years
        noaa_baseline = matched["Rectangle_C"].mean()
        bcsd5_baseline = matched["BCSD5_raw_C"].mean()

        # Additive mean-bias correction
        historical_bias = bcsd5_baseline - noaa_baseline
        matched["BCSD5_C"] = (
            matched["BCSD5_raw_C"] - historical_bias
        )

        # Both anomaly series now use the NOAA 1950-1999 baseline
        matched["Rectangle_anomaly"] = (
            matched["Rectangle_C"] - noaa_baseline
        )
        matched["BCSD5_anomaly"] = (
            matched["BCSD5_C"] - noaa_baseline
        )

        # Difference is calculated after BCSD5 calibration
        matched["Difference"] = (
            matched["Rectangle_C"] - matched["BCSD5_C"]
        )

        print(f"NOAA baseline: {noaa_baseline:.3f} °C")
        print(f"Raw BCSD5 baseline: {bcsd5_baseline:.3f} °C")
        print(f"BCSD5 historical bias (raw - NOAA): {historical_bias:.3f} °C")
        print(
            f"Calibrated BCSD5 baseline: "
            f"{matched['BCSD5_C'].mean():.3f} °C"
        )

        rect_trend = calculate_trend(matched, "Rectangle_C")
        bcsd5_trend = calculate_trend(matched, "BCSD5_C")
        trend_test = trend_difference_test(matched)
        comp_stats = calculate_comparison_statistics(matched)

        # Save matched records
        matched.to_csv(
            rcp_outdir /
            f"{period_name.replace('-', '_')}_matched_data.csv",
            index=False
        )

        # Combined 3-panel figure: timeseries + scatter + difference
        composite_dir = OUTPUT_DIR / "combined_3panel_figures"
        plot_composite_3panel(
            matched,
            period_name,
            rcp_key,
            {**trend_test, **comp_stats},
            rect_trend,
            bcsd5_trend,
            composite_dir
        )

        # Summary row
        result = {
            "RCP": rcp_label,
            "RCP_key": rcp_key,
            "N_models": len(rcp_model_dict[rcp_key]),
            "Period": period_name,
            "N_years": len(matched),
            "NOAA_1950_1999_baseline_C": noaa_baseline,
            "BCSD5_raw_1950_1999_baseline_C": bcsd5_baseline,
            "BCSD5_historical_bias_raw_minus_NOAA_C": historical_bias,
            "BCSD5_calibrated_1950_1999_baseline_C": matched["BCSD5_C"].mean(),

            "NOAA_trend_C_per_decade": rect_trend["Slope_C_per_decade"],
            "NOAA_trend_R2": rect_trend["R_squared"],
            "NOAA_trend_p": rect_trend["P_value"],

            "BCSD5_RCP_trend_C_per_decade": bcsd5_trend["Slope_C_per_decade"],
            "BCSD5_RCP_trend_R2": bcsd5_trend["R_squared"],
            "BCSD5_RCP_trend_p": bcsd5_trend["P_value"],

            "Trend_difference_C_per_decade":
                trend_test["Slope_difference_C_per_decade"],
            "Trend_difference_p":
                trend_test["Trend_difference_p"],

            "Correlation_r": comp_stats["Correlation_r"],
            "Correlation_p": comp_stats["Correlation_p"],
            "Scatter_R2": comp_stats["Scatter_R_squared"],

            "Mean_bias_NOAA_minus_BCSD5_C":
                comp_stats["Mean_bias_NOAA_minus_BCSD5_C"],
            "MAE_C": comp_stats["MAE_C"],
            "RMSE_C": comp_stats["RMSE_C"],
            "Difference_std_C": comp_stats["Difference_std_C"],
        }

        all_results.append(result)
        all_matched_data.append(
            matched.assign(
                RCP=rcp_label,
                RCP_key=rcp_key,
                Period=period_name
            )
        )

        print(f"N = {len(matched)}")
        print(
            f"NOAA trend: {rect_trend['Slope_C_per_decade']:.3f} "
            f"°C/decade"
        )
        print(
            f"BCSD5 {rcp_label} trend: "
            f"{bcsd5_trend['Slope_C_per_decade']:.3f} °C/decade"
        )
        print(
            f"Trend-difference p = {trend_test['Trend_difference_p']:.4g}"
        )
        print(
            f"r = {comp_stats['Correlation_r']:.3f}, "
            f"p = {comp_stats['Correlation_p']:.4g}"
        )


# ============================================================
# 12. SAVE COMBINED RESULTS
# ============================================================

results_df = pd.DataFrame(all_results)
results_df.to_csv(
    OUTPUT_DIR / "NOAA_BCSD5_RCP_comparison_summary_all.csv",
    index=False
)

if all_matched_data:
    combined_matched = pd.concat(all_matched_data, ignore_index=True)
    combined_matched.to_csv(
        OUTPUT_DIR / "NOAA_BCSD5_RCP_all_matched_data.csv",
        index=False
    )

    # Separate 4-panel figure containing only the Water Year time-series panels
    plot_water_year_4panel(
        combined_matched,
        OUTPUT_DIR / "Water_Year_4RCPs_4panel"
    )

    # Separate 4-panel scatter figure: NOAA vs calibrated BCSD5 Water Year anomalies
    plot_water_year_scatter_4panel(
        combined_matched,
        OUTPUT_DIR / "Water_Year_4RCPs_scatter_4panel"
    )

# Combined model counts
pd.DataFrame({
    "RCP": [RCP_MAP[r] for r in RCP_MAP],
    "RCP_key": list(RCP_MAP.keys()),
    "N_models": [len(rcp_model_dict[r]) for r in RCP_MAP],
}).to_csv(
    OUTPUT_DIR / "BCSD5_model_counts_by_RCP.csv",
    index=False
)


# ============================================================
# 13. COMPLETE
# ============================================================

print("\\n" + "=" * 70)
print("RCP-SPECIFIC NOAA vs BCSD5 COMPARISON COMPLETE")
print("=" * 70)
print(f"Output directory: {OUTPUT_DIR}")
print("\\nSummary:")
print(results_df.to_string(index=False))
