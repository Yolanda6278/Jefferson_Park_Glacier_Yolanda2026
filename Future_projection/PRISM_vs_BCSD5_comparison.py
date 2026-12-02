from pathlib import Path
import pandas as pd
import numpy as np
import os

# ============================================================
# 1. FILE PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

tas_file = BASE_DIR / "LLNL_downscaled_RCPs_Jeff_Park_Glacier" / "bcsd5" / "tas.csv"

projection_file = BASE_DIR / "LLNL_downscaled_RCPs_Jeff_Park_Glacier" / "bcsd5" / "Projections5.txt"

# PRISM observational temperature data
prism_file = BASE_DIR / "PRISM_ppt_tmin_tmean_tmax_Preliminary_800m_197901_202610_44.6841_-121.8070.csv"

output_folder = BASE_DIR / "PRISM_vs_BCSD5_Comparison_outputs"

os.makedirs(output_folder, exist_ok=True)


# ============================================================
# 2. READ TEMPERATURE DATA
# ============================================================

# CSV has no proper column headers
tas = pd.read_csv(tas_file, header=None)

# First two columns = Year and Month
tas = tas.rename(columns={
    0: "Year",
    1: "Month"
})

# Convert Year and Month to integers
tas["Year"] = tas["Year"].astype(int)
tas["Month"] = tas["Month"].astype(int)

# Temperature columns
temperature_columns = tas.columns[2:]


# ============================================================
# 3. READ PROJECTION NAMES
# ============================================================

with open(projection_file, "r") as f:
    projection_names = [
        line.strip().split("#")[0].strip()
        for line in f
        if line.strip()
    ]

# Check number of projections
assert len(projection_names) == len(temperature_columns), \
    "Number of projection names does not match temperature columns!"

# Rename temperature columns using projection names
tas.columns = ["Year", "Month"] + projection_names

print("Number of projections:", len(projection_names))


# ============================================================
# 4. DEFINE WATER YEAR
# ============================================================

# Water Year:
# October previous year - September current year
#
# Example:
# WY 1991 = October 1990 - September 1991

tas["Water_Year"] = np.where(
    tas["Month"] >= 10,
    tas["Year"] + 1,
    tas["Year"]
)


# ============================================================
# 5. CALCULATE WATER YEAR AVERAGE TEMPERATURE
# ============================================================
tas[projection_names] = tas[projection_names].apply(
    pd.to_numeric, errors="coerce"
)

wya = tas.groupby("Water_Year")[projection_names].mean()

# Only retain complete water years (12 months)
month_count = tas.groupby("Water_Year")["Month"].count()

wya = wya.loc[month_count == 12]

print("\nWYA data:")
print(wya.head())

print("\nWYA period:")
print(wya.index.min(), "-", wya.index.max())


# ============================================================
# 6. CALCULATE 1991-2020 BASELINE FOR EACH PROJECTION
# ============================================================

baseline_start = 1991
baseline_end = 2020

baseline = wya.loc[
    baseline_start:baseline_end
].mean()

print("\nBaseline calculated for:")
print(baseline_start, "-", baseline_end)


# ============================================================
# 7. CALCULATE TEMPERATURE ANOMALIES
# ============================================================

wya_anomaly = wya.subtract(baseline, axis="columns")


# ============================================================
# 8. SAVE OUTPUTS
# ============================================================

# WYA absolute temperature
wya.to_csv(
    os.path.join(output_folder, "BCSD5_WYA_temperature.csv")
)

# Baseline temperature for every projection
baseline.to_csv(
    os.path.join(output_folder, "BCSD5_1991-2020_WYA_baseline.csv"),
    header=["Baseline_Temperature"]
)

# WYA temperature anomaly
wya_anomaly.to_csv(
    os.path.join(output_folder, "BCSD5_WYA_temperature_anomaly.csv")
)


# ============================================================
# 9. PRINT SUMMARY
# ============================================================

print("\nProcessing complete!")

print("\nWYA temperature shape:")
print(wya.shape)

print("\nAnomaly shape:")
print(wya_anomaly.shape)

print("\nExample baseline temperatures:")
print(baseline.head())

print("\nExample anomalies:")
print(wya_anomaly.iloc[:5, :5])

# ============================================================
# 10. READ AND PROCESS PRISM TEMPERATURE DATA
# ============================================================

# PRISM file contains 10 lines of metadata
prism = pd.read_csv(prism_file, skiprows=10)

# Convert Date to datetime
prism["Date"] = pd.to_datetime(prism["Date"], format="%Y-%m")

# Extract Year and Month
prism["Year"] = prism["Date"].dt.year
prism["Month"] = prism["Date"].dt.month

# Convert tmean to numeric
prism["tmean (degrees C)"] = pd.to_numeric(
    prism["tmean (degrees C)"],
    errors="coerce"
)

# Define Water Year
# October previous year - September current year

prism["Water_Year"] = np.where(
    prism["Month"] >= 10,
    prism["Year"] + 1,
    prism["Year"]
)

# Calculate Water Year Average Temperature
prism_wya = prism.groupby("Water_Year")["tmean (degrees C)"].mean()

# Only retain complete Water Years
prism_month_count = prism.groupby("Water_Year")["Month"].count()

prism_wya = prism_wya.loc[
    prism_month_count == 12
]

print("\nPRISM WYA period:")
print(prism_wya.index.min(), "-", prism_wya.index.max())


# ============================================================
# 11. CALCULATE PRISM 1991-2020 BASELINE AND ANOMALY
# ============================================================

baseline_start = 1991
baseline_end = 2020

prism_baseline = prism_wya.loc[
    baseline_start:baseline_end
].mean()

prism_anomaly = prism_wya - prism_baseline

print("\nPRISM baseline:")
print(prism_baseline)

print("\nPRISM anomaly mean during 1991-2020:")
print(prism_anomaly.loc[1991:2020].mean())


# Save PRISM outputs

prism_wya.to_csv(
    os.path.join(output_folder, "PRISM_WYA_temperature.csv"),
    header=["WYA_Temperature"]
)

pd.Series(
    [prism_baseline],
    index=["1991-2020"]
).to_csv(
    os.path.join(output_folder, "PRISM_1991-2020_WYA_baseline.csv"),
    header=["Baseline_Temperature"]
)

prism_anomaly.to_csv(
    os.path.join(output_folder, "PRISM_WYA_temperature_anomaly.csv"),
    header=["Temperature_Anomaly"]
)

# ============================================================
# 11B. CALIBRATE BCSD5 TO PRISM 1991-2020 ABSOLUTE BASELINE
# ============================================================

# Calculate historical baseline temperature for each BCSD5 projection
bcsd5_baseline = wya.loc[
    baseline_start:baseline_end
].mean()

# Calculate bias relative to PRISM baseline
bcsd5_bias = bcsd5_baseline - prism_baseline

# Correct each projection using its own historical bias
wya_calibrated = wya.subtract(bcsd5_bias, axis="columns")

# Calculate temperature anomaly relative to PRISM baseline
wya_calibrated_anomaly = wya_calibrated - prism_baseline

print("\nBCSD5 calibration to PRISM:")
print("PRISM baseline:", prism_baseline)

print("\nMean calibrated BCSD5 baseline:")
print(
    wya_calibrated.loc[
        baseline_start:baseline_end
    ].mean().mean()
)

print("\nMean calibrated BCSD5 anomaly during 1991-2020:")
print(
    wya_calibrated_anomaly.loc[
        baseline_start:baseline_end
    ].mean().mean()
)

# Save calibrated BCSD5 temperature

wya_calibrated.to_csv(
    os.path.join(
        output_folder,
        "BCSD5_WYA_temperature_PRISM_calibrated.csv"
    )
)

wya_calibrated_anomaly.to_csv(
    os.path.join(
        output_folder,
        "BCSD5_WYA_temperature_anomaly_PRISM_baseline.csv"
    )
)

bcsd5_bias.to_csv(
    os.path.join(
        output_folder,
        "BCSD5_PRISM_baseline_bias.csv"
    ),
    header=["Temperature_Bias"]
)

# ============================================================
# CHECK BASELINE ALIGNMENT
# ============================================================

# PRISM 1991-2020 absolute temperature baseline
print("PRISM baseline:")
print(prism_baseline)

# Mean calibrated BCSD5 temperature during 1991-2020
calibrated_baseline = wya_calibrated.loc[1991:2020].mean()

print("\nMean calibrated BCSD5 baseline:")
print(calibrated_baseline.mean())

print("\nDifference from PRISM baseline:")
print(calibrated_baseline - prism_baseline)

print("\nMean difference across all projections:")
print((calibrated_baseline - prism_baseline).mean())

print("\nMaximum absolute difference:")
print((calibrated_baseline - prism_baseline).abs().max())

# ============================================================
# 12. READ BCSD5 ANOMALY DATA AND CALCULATE ENSEMBLE STATISTICS
# ============================================================

bcsd5_anomaly_file = os.path.join(
    output_folder,
    "BCSD5_WYA_temperature_anomaly.csv"
)

bcsd5_anomaly = pd.read_csv(
    bcsd5_anomaly_file,
    index_col=0
)

# Convert Water Year index to integer
bcsd5_anomaly.index = bcsd5_anomaly.index.astype(int)

# Calculate ensemble statistics for each year

bcsd5_ensemble_mean = bcsd5_anomaly.mean(axis=1)

bcsd5_ensemble_5th = bcsd5_anomaly.quantile(
    0.05,
    axis=1
)

bcsd5_ensemble_95th = bcsd5_anomaly.quantile(
    0.95,
    axis=1
)

bcsd5_ensemble_median = bcsd5_anomaly.median(axis=1)


# ============================================================
# 13. SELECT COMMON HISTORICAL PERIOD
# ============================================================

# PRISM and BCSD5 must have the same years for comparison

common_years = prism_anomaly.index.intersection(
    bcsd5_anomaly.index
)

# Restrict comparison to historical PRISM period
common_years = common_years[
    (common_years >= prism_anomaly.index.min()) &
    (common_years <= prism_anomaly.index.max())
]

prism_comparison = prism_anomaly.loc[common_years]

bcsd5_mean_comparison = bcsd5_ensemble_mean.loc[common_years]

bcsd5_5th_comparison = bcsd5_ensemble_5th.loc[common_years]

bcsd5_95th_comparison = bcsd5_ensemble_95th.loc[common_years]


print("\nHistorical comparison period:")
print(common_years.min(), "-", common_years.max())

print("\nNumber of comparison years:")
print(len(common_years))


# ============================================================
# HELPER: ADD STATISTICS BOXES TO HISTORICAL COMPARISON PLOTS
# ============================================================

def add_comparison_statistics(ax, years, prism_values, bcsd5_values):
    """Add trend-rate and correlation statistics in the reference figure style."""
    from scipy.stats import linregress
    import statsmodels.api as sm

    years = np.asarray(years, dtype=float)
    prism_values = np.asarray(prism_values, dtype=float)
    bcsd5_values = np.asarray(bcsd5_values, dtype=float)

    prism_fit = linregress(years, prism_values)
    bcsd5_fit = linregress(years, bcsd5_values)

    # Test whether the two time-series have significantly different slopes
    # using a year-by-dataset interaction in a pooled OLS model.
    year_centered = years - years.mean()
    y = np.concatenate([prism_values, bcsd5_values])
    year_term = np.concatenate([year_centered, year_centered])
    dataset_term = np.concatenate([np.zeros(len(years)), np.ones(len(years))])
    interaction = year_term * dataset_term
    X = sm.add_constant(np.column_stack([year_term, dataset_term, interaction]))
    interaction_fit = sm.OLS(y, X).fit()
    slope_difference_p = interaction_fit.pvalues[3]

    corr_fit = linregress(prism_values, bcsd5_values)
    r = corr_fit.rvalue
    r_squared = r ** 2
    corr_p = corr_fit.pvalue

    top_text = (
        f"PRISM: {prism_fit.slope * 10:.3f} °C/decade\n"
        f"BCSD5: {bcsd5_fit.slope * 10:.3f} °C/decade\n"
        f"Trend difference p = {slope_difference_p:.3f}"
    )
    bottom_text = (
        f"Correlation (r): {r:.3f}\n"
        f"R²: {r_squared:.3f}\n"
        f"Correlation p-value: {corr_p:.4f}"
    )

    ax.text(
        0.01, 0.98, top_text, transform=ax.transAxes,
        ha="left", va="top", fontsize=10,
        bbox=dict(boxstyle="round", facecolor="white", edgecolor="gray", alpha=0.9)
    )
    ax.text(
        0.99, 0.02, bottom_text, transform=ax.transAxes,
        ha="right", va="bottom", fontsize=10,
        bbox=dict(boxstyle="round", facecolor="white", edgecolor="gray", alpha=0.9)
    )


# ============================================================
# 14. PLOT PRISM VS BCSD5 HISTORICAL TEMPERATURE ANOMALIES
# ============================================================

import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(12, 6))

# BCSD5 ensemble spread
plt.fill_between(
    common_years,
    bcsd5_5th_comparison,
    bcsd5_95th_comparison,
    color="lightgray",
    alpha=0.6,
    label="BCSD5 5th–95th percentile"
)

# BCSD5 ensemble mean
plt.plot(
    common_years,
    bcsd5_mean_comparison,
    color="black",
    linewidth=2,
    label="BCSD5 ensemble mean"
)

# PRISM observation
plt.plot(
    common_years,
    prism_comparison,
    color="#e65715",
    linewidth=2,
    label="PRISM observation"
)

# Linear trends for the two datasets (°C per decade)
prism_trend = np.polyfit(common_years, prism_comparison, 1)
bcsd5_trend = np.polyfit(common_years, bcsd5_mean_comparison, 1)

plt.plot(
    common_years,
    np.polyval(prism_trend, common_years),
    color="red",
    linestyle="--",
    linewidth=2,
    label=f"PRISM linear trend"
)

plt.plot(
    common_years,
    np.polyval(bcsd5_trend, common_years),
    color="black",
    linestyle="--",
    linewidth=2,
    label=f"BCSD5 ensemble mean trend"
)

plt.axhline(
    0,
    color="gray",
    linestyle="--",
    linewidth=1
)

plt.xlabel("Water Year", fontsize=14)

plt.ylabel(
    "Temperature Anomaly (°C)",
    fontsize=12
)

plt.title(
    "PRISM vs BCSD5 Historical Temperature Anomalies",
    fontsize=16,
    fontweight="bold"
)

add_comparison_statistics(ax, common_years, prism_comparison, bcsd5_mean_comparison)

plt.legend()

plt.grid(
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        output_folder,
        "PRISM_vs_BCSD5_Historical_Anomaly.png"
    ),
    dpi=300
)

plt.show()


# ============================================================
# 14B. PLOT PRISM VS BCSD5 HISTORICAL ANOMALIES BY RCP
#      COMBINED INTO ONE 4-PANEL FIGURE
# ============================================================

# Identify RCP for each projection using the projection names
rcp_groups_historical = {
    "RCP 2.6": [],
    "RCP 4.5": [],
    "RCP 6.0": [],
    "RCP 8.5": []
}

for projection in projection_names:
    if projection.endswith("rcp26"):
        rcp_groups_historical["RCP 2.6"].append(projection)
    elif projection.endswith("rcp45"):
        rcp_groups_historical["RCP 4.5"].append(projection)
    elif projection.endswith("rcp60"):
        rcp_groups_historical["RCP 6.0"].append(projection)
    elif projection.endswith("rcp85"):
        rcp_groups_historical["RCP 8.5"].append(projection)

rcp_order_historical = ["RCP 2.6", "RCP 4.5", "RCP 6.0", "RCP 8.5"]

# Create one 2 x 2 figure with a shared legend and common axis scales
fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 11),
    sharex=True,
    sharey=True
)

axes = axes.flatten()

from matplotlib.lines import Line2D

for ax, rcp_name in zip(axes, rcp_order_historical):

    rcp_models = rcp_groups_historical[rcp_name]

    if not rcp_models:
        ax.set_visible(False)
        print(f"Warning: no projections found for {rcp_name}; skipping panel.")
        continue

    # Calculate ensemble statistics using only models assigned to this RCP
    rcp_anomaly = bcsd5_anomaly[rcp_models].loc[common_years]
    rcp_mean = rcp_anomaly.mean(axis=1)
    rcp_5th = rcp_anomaly.quantile(0.05, axis=1)
    rcp_95th = rcp_anomaly.quantile(0.95, axis=1)

    # BCSD5 ensemble spread
    ax.fill_between(
        common_years,
        rcp_5th,
        rcp_95th,
        color="lightgray",
        alpha=0.6,
        linewidth=0
    )

    # BCSD5 ensemble mean
    ax.plot(
        common_years,
        rcp_mean,
        color="black",
        linewidth=2
    )

    # PRISM observation
    ax.plot(
        common_years,
        prism_comparison,
        color="#e65715",
        linewidth=2
    )

    # Linear trends for PRISM and this RCP's BCSD5 ensemble mean
    prism_rcp_trend = np.polyfit(common_years, prism_comparison, 1)
    rcp_mean_trend = np.polyfit(common_years, rcp_mean, 1)

    ax.plot(
        common_years,
        np.polyval(prism_rcp_trend, common_years),
        color="red",
        linestyle="--",
        linewidth=2
    )

    ax.plot(
        common_years,
        np.polyval(rcp_mean_trend, common_years),
        color="black",
        linestyle="--",
        linewidth=2
    )

    ax.axhline(
        0,
        color="gray",
        linestyle="--",
        linewidth=1
    )

    ax.set_title(
        rcp_name,
        fontsize=14,
        fontweight="bold"
    )

    # Keep the same historical period and scale in all four panels
    ax.set_xlim(common_years.min(), common_years.max())
    ax.grid(alpha=0.3)

    # Retain the existing statistics boxes for each RCP comparison
    add_comparison_statistics(
        ax,
        common_years,
        prism_comparison,
        rcp_mean
    )

    print(
        f"{rcp_name}: {len(rcp_models)} projections; "
        f"PRISM trend = {prism_rcp_trend[0] * 10:.3f} °C/decade; "
        f"BCSD5 trend = {rcp_mean_trend[0] * 10:.3f} °C/decade"
    )

# Shared axis labels
# Move the x-axis title above the shared legend to prevent overlap.
fig.supxlabel("Water Year", fontsize=14, y=0.145)
fig.supylabel("Temperature Anomaly (°C)", fontsize=14)

# One concise shared legend for the entire figure
shared_legend = [
    Line2D(
        [0], [0],
        color="lightgray",
        linewidth=8,
        alpha=0.8,
        label="BCSD5 5th–95th percentile"
    ),
    Line2D(
        [0], [0],
        color="#e65715",
        linewidth=2,
        label="PRISM observation"
    ),
    Line2D(
        [0], [0],
        color="black",
        linewidth=2,
        label="BCSD5 mean"
    ),
    Line2D(
        [0], [0],
        color="red",
        linestyle="--",
        linewidth=2,
        label="PRISM trend"
    ),
    Line2D(
        [0], [0],
        color="black",
        linestyle="--",
        linewidth=2,
        label="BCSD5 mean trend"
    )
]

fig.legend(
    handles=shared_legend,
    loc="lower center",
    ncol=3,
    fontsize=11,
    frameon=True,
    handlelength=2.0,
    handletextpad=0.8,
    columnspacing=1.2,
    borderpad=0.4,
    labelspacing=0.5,
    bbox_to_anchor=(0.5, 0.08)
)

fig.suptitle(
    "PRISM vs BCSD5 Historical Temperature Anomalies by RCP",
    fontsize=16,
    fontweight="bold",
    y=0.98
)

# Reserve a dedicated bottom margin for the x-axis title and legend.
plt.tight_layout(rect=[0.03, 0.15, 1, 0.95])

output_name = "PRISM_vs_BCSD5_Historical_Anomalies_4Panel.png"

plt.savefig(
    os.path.join(output_folder, output_name),
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print(f"Saved combined four-panel historical comparison: {output_name}")


# ============================================================
# 15. CALCULATE HISTORICAL STATISTICS
# ============================================================

from scipy.stats import linregress

# ------------------------------------------------------------
# PRISM statistics
# ------------------------------------------------------------

prism_mean = prism_comparison.mean()

prism_std = prism_comparison.std()

prism_trend = linregress(
    common_years,
    prism_comparison
)

prism_trend_decade = prism_trend.slope * 10


# ------------------------------------------------------------
# BCSD5 ensemble mean statistics
# ------------------------------------------------------------

bcsd5_mean = bcsd5_mean_comparison.mean()

bcsd5_std = bcsd5_mean_comparison.std()

bcsd5_trend = linregress(
    common_years,
    bcsd5_mean_comparison
)

bcsd5_trend_decade = bcsd5_trend.slope * 10


# ------------------------------------------------------------
# Comparison statistics
# ------------------------------------------------------------

correlation = np.corrcoef(
    prism_comparison,
    bcsd5_mean_comparison
)[0, 1]

rmse = np.sqrt(
    np.mean(
        (prism_comparison - bcsd5_mean_comparison) ** 2
    )
)

bias = np.mean(
    bcsd5_mean_comparison - prism_comparison
)


# ============================================================
# 16. CALCULATE TREND DISTRIBUTION OF INDIVIDUAL PROJECTIONS
# ============================================================

projection_trends = []

for projection in bcsd5_anomaly.columns:

    projection_data = bcsd5_anomaly.loc[common_years, projection]

    trend = linregress(
        common_years,
        projection_data
    )

    projection_trends.append(
        trend.slope * 10
    )

projection_trends = np.array(projection_trends)

# ============================================================
# CALCULATE BCSD5 ENSEMBLE COVERAGE
# ============================================================

prism_within_ensemble = (
    (prism_comparison >= bcsd5_5th_comparison) &
    (prism_comparison <= bcsd5_95th_comparison)
)

coverage_percentage = (
    prism_within_ensemble.sum() /
    len(prism_within_ensemble)
) * 100

print("\nPRISM within BCSD5 5th-95th percentile range:")
print(f"{coverage_percentage:.2f}%")

# ============================================================
# 17. PRINT RESULTS
# ============================================================

print("\n" + "=" * 60)

print("HISTORICAL TEMPERATURE COMPARISON")
print("=" * 60)

print("\nPRISM:")
print(f"Mean anomaly: {prism_mean:.3f} °C")
print(f"Standard deviation: {prism_std:.3f} °C")
print(f"Trend: {prism_trend_decade:.3f} °C/decade")
print(f"Trend p-value: {prism_trend.pvalue:.4f}")

print("\nBCSD5 Ensemble Mean:")
print(f"Mean anomaly: {bcsd5_mean:.3f} °C")
print(f"Standard deviation: {bcsd5_std:.3f} °C")
print(f"Trend: {bcsd5_trend_decade:.3f} °C/decade")
print(f"Trend p-value: {bcsd5_trend.pvalue:.4f}")

print("\nComparison:")
print(f"Correlation: {correlation:.3f}")
print(f"RMSE: {rmse:.3f} °C")
print(f"Bias (BCSD5 - PRISM): {bias:.3f} °C")

print("\nIndividual BCSD5 Projection Trends:")
print(f"Mean trend: {projection_trends.mean():.3f} °C/decade")
print(f"Median trend: {np.median(projection_trends):.3f} °C/decade")
print(f"5th percentile: {np.percentile(projection_trends, 5):.3f} °C/decade")
print(f"95th percentile: {np.percentile(projection_trends, 95):.3f} °C/decade")
print(f"Minimum trend: {projection_trends.min():.3f} °C/decade")
print(f"Maximum trend: {projection_trends.max():.3f} °C/decade")


# ============================================================
# 18. SAVE HISTORICAL COMPARISON STATISTICS
# ============================================================

comparison_statistics = pd.DataFrame({
    "Statistic": [
        "Mean anomaly",
        "Standard deviation",
        "Linear trend (°C/decade)",
        "Trend p-value",
        "Correlation with PRISM",
        "RMSE",
        "Bias (BCSD5 - PRISM)"
    ],

    "PRISM": [
        prism_mean,
        prism_std,
        prism_trend_decade,
        prism_trend.pvalue,
        np.nan,
        np.nan,
        np.nan
    ],

    "BCSD5 Ensemble Mean": [
        bcsd5_mean,
        bcsd5_std,
        bcsd5_trend_decade,
        bcsd5_trend.pvalue,
        correlation,
        rmse,
        bias
    ]
})

comparison_statistics.to_csv(
    os.path.join(
        output_folder,
        "PRISM_vs_BCSD5_Historical_Statistics.csv"
    ),
    index=False
)


# Save individual projection trend results

projection_trend_df = pd.DataFrame({
    "Projection": bcsd5_anomaly.columns,
    "Trend (°C/decade)": projection_trends
})

projection_trend_df.to_csv(
    os.path.join(
        output_folder,
        "BCSD5_Historical_Projection_Trends.csv"
    ),
    index=False
)


print("\nHistorical comparison completed!")

# ============================================================
# 19. FUTURE TEMPERATURE THRESHOLD EXCEEDANCE
# ============================================================

# Temperature thresholds derived from historical PRISM-AAR relationship

thresholds = {
    "Low threshold (-0.083°C)": -0.083,
    "Primary threshold (+0.431°C)": 0.431,
    "High threshold (+0.945°C)": 0.945
}

# Future period
future_start = 2021
future_end = 2099

projection_anomaly = wya_calibrated_anomaly.loc[
    1980:2099
]

print("\nFuture projection period:")
print(projection_anomaly.index.min(), "-", projection_anomaly.index.max())

print("\nNumber of projections:")
print(projection_anomaly.shape[1])

# ------------------------------------------------------------
# Calculate annual exceedance percentage
# ------------------------------------------------------------

exceedance_percentage = pd.DataFrame(
    index=projection_anomaly.index
)

for threshold_name, threshold_value in thresholds.items():

    exceedance_percentage[threshold_name] = (
        ((projection_anomaly > threshold_value).sum(axis=1))
        / projection_anomaly.shape[1]
        * 100
    )

print("\nAnnual exceedance percentage:")
print(exceedance_percentage.head())

# ------------------------------------------------------------
# Calculate 7-year moving average
# ------------------------------------------------------------

exceedance_percentage_7yr = exceedance_percentage.rolling(
    window=7,
    center=True
).mean()


# ------------------------------------------------------------
# Save exceedance percentages
# ------------------------------------------------------------

exceedance_percentage.to_csv(
    os.path.join(
        output_folder,
        "BCSD5_Annual_Temperature_Threshold_Exceedance.csv"
    )
)

exceedance_percentage_7yr.to_csv(
    os.path.join(
        output_folder,
        "BCSD5_7yr_Moving_Average_Threshold_Exceedance.csv"
    )
)


# ============================================================
# 20. PLOT TEMPERATURE THRESHOLD EXCEEDANCE BY RCP
# ============================================================

# ------------------------------------------------------------
# Define thresholds
# ------------------------------------------------------------

thresholds = {
    "-0.083°C": -0.083,
    "+0.431°C": 0.431,
    "+0.945°C": 0.945
}

threshold_colors = {
    "-0.083°C": "#287C8E",
    "+0.431°C": "#E5B04A",
    "+0.945°C": "#D18445"
}

# ------------------------------------------------------------
# Identify RCP for each projection
# ------------------------------------------------------------

rcp_groups = {
    "RCP 2.6": [],
    "RCP 4.5": [],
    "RCP 6.0": [],
    "RCP 8.5": []
}

for projection in projection_names:

    if projection.endswith("rcp26"):
        rcp_groups["RCP 2.6"].append(projection)

    elif projection.endswith("rcp45"):
        rcp_groups["RCP 4.5"].append(projection)

    elif projection.endswith("rcp60"):
        rcp_groups["RCP 6.0"].append(projection)

    elif projection.endswith("rcp85"):
        rcp_groups["RCP 8.5"].append(projection)


# ------------------------------------------------------------
# Print number of projections in each RCP
# ------------------------------------------------------------

print("\nNumber of projections in each RCP:")

for rcp_name, models in rcp_groups.items():
    print(f"{rcp_name}: {len(models)}")


# ------------------------------------------------------------
# Create 2 x 2 plots
# ------------------------------------------------------------

fig, axes = plt.subplots(
    2, 2,
    figsize=(14, 10),
    sharex=True,
    sharey=True
)

axes = axes.flatten()

rcp_order = [
    "RCP 2.6",
    "RCP 4.5",
    "RCP 6.0",
    "RCP 8.5"
]


# ------------------------------------------------------------
# Plot each RCP
# ------------------------------------------------------------

for ax, rcp_name in zip(axes, rcp_order):

    models = rcp_groups[rcp_name]

    n_models = len(models)

    print(f"\nProcessing {rcp_name}: {n_models} projections")

    # Get temperature data for this RCP
    rcp_temperature = wya_calibrated_anomaly[models]

    # Calculate percentage exceeding each threshold
    rcp_exceedance = pd.DataFrame(
        index=rcp_temperature.index
    )

    for threshold_name, threshold_value in thresholds.items():

        rcp_exceedance[threshold_name] = (
            (rcp_temperature > threshold_value).sum(axis=1)
            / n_models
            * 100
        )

    # --------------------------------------------------------
    # Plot each threshold
    # --------------------------------------------------------

    for threshold_name in thresholds.keys():

        ax.plot(
            rcp_exceedance.index,
            rcp_exceedance[threshold_name],
            color=threshold_colors[threshold_name],
            linewidth=1.8,
            label=threshold_name
        )

    # --------------------------------------------------------
    # Formatting
    # --------------------------------------------------------

    ax.set_title(
        f"{rcp_name} Annual Temperature Average",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlim(1980, 2099)

    ax.set_ylim(0, 100)

    ax.set_xticks(
        np.arange(1980, 2100, 20)
    )

    ax.set_yticks(
        np.arange(0, 101, 20)
    )

    ax.grid(
        alpha=0.3
    )

    ax.legend(
        loc="upper left",
        fontsize=10,
        title="Temperature threshold"
    )


# ------------------------------------------------------------
# Shared axis labels
# ------------------------------------------------------------

fig.supxlabel(
    "Water Year",
    fontsize=15
)

fig.supylabel(
    "Percentage of Models Exceeding Threshold (%)",
    fontsize=15
)


# ------------------------------------------------------------
# Layout
# ------------------------------------------------------------

plt.tight_layout()

plt.savefig(
    os.path.join(
        output_folder,
        "BCSD5_RCP_Temperature_Threshold_Exceedance.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ============================================================
# 21. PLOT ALL TEMPERATURE THRESHOLDS WITH 7-YEAR MOVING AVERAGE
# ============================================================

plt.figure(figsize=(14, 7))

# ------------------------------------------------------------
# Background shading (retained from the original figure)
# ------------------------------------------------------------

plt.axvspan(2021, 2040, color="red", alpha=0.15)
plt.axvspan(2040, 2060, color="red", alpha=0.25)
plt.axvspan(2060, 2080, color="red", alpha=0.35)
plt.axvspan(2080, 2099, color="red", alpha=0.45)

# ------------------------------------------------------------
# Map short threshold labels used for colours to the actual
# DataFrame column names used in Section 19
# ------------------------------------------------------------

threshold_column_mapping = {
    "-0.083°C": "Low threshold (-0.083°C)",
    "+0.431°C": "Primary threshold (+0.431°C)",
    "+0.945°C": "High threshold (+0.945°C)"
}

# Plot annual percentages (light lines) and 7-year moving
# averages (solid lines) for all three thresholds.

for threshold_name in threshold_column_mapping:

    column_name = threshold_column_mapping[threshold_name]
    color = threshold_colors[threshold_name]

    # Annual percentage: pale, thin line
    plt.plot(
        exceedance_percentage.index,
        exceedance_percentage[column_name],
        color=color,
        alpha=0.30,
        linewidth=1.0
    )

    # 7-year moving average: solid, thicker line
    series = exceedance_percentage_7yr[column_name]
    plt.plot(
        exceedance_percentage_7yr.index,
        series,
        color=color,
        linewidth=2.8,
        label=f"7-year moving average ({threshold_name})"
    )

    # Mark the first year the 7-year moving average reaches 60%
    target_percentage = 60
    crossing_years = series[series >= target_percentage].index

    if len(crossing_years) > 0:
        first_year = crossing_years[0]
        first_percentage = series.loc[first_year]

        plt.scatter(
            first_year,
            first_percentage,
            color=color,
            s=75,
            edgecolor="black",
            zorder=5
        )

        plt.annotate(
            f"{first_year}",
            xy=(first_year, first_percentage),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
            fontsize=10,
            fontweight="bold"
        )

        print(
            f"{threshold_name} first reaches {target_percentage}% "
            f"using 7-year moving average in {first_year}"
        )
    else:
        print(
            f"{threshold_name} does not reach {target_percentage}% "
            "using the 7-year moving average"
        )

# ------------------------------------------------------------
# Separate legend entries for line style and threshold colour
# ------------------------------------------------------------

from matplotlib.lines import Line2D

style_legend = [
    Line2D([0], [0], color="gray", alpha=0.35, linewidth=1.2,
           label="Annual percentage"),
    Line2D([0], [0], color="gray", linewidth=2.8,
           label="7-year moving average")
]

threshold_legend = [
    Line2D([0], [0], color=threshold_colors["-0.083°C"], linewidth=2.8,
           label="-0.083°C"),
    Line2D([0], [0], color=threshold_colors["+0.431°C"], linewidth=2.8,
           label="+0.431°C"),
    Line2D([0], [0], color=threshold_colors["+0.945°C"], linewidth=2.8,
           label="+0.945°C")
]

legend1 = plt.legend(handles=style_legend, loc="upper left", title="Line style")
plt.gca().add_artist(legend1)
plt.legend(handles=threshold_legend, loc="upper center", title="Temperature threshold")

# ------------------------------------------------------------
# Formatting
# ------------------------------------------------------------

plt.xlabel("Water Year", fontsize=15)
plt.ylabel("Projections Exceeding Threshold (%)", fontsize=15)

plt.title(
    "Future Exceedance of Temperature Thresholds",
    fontsize=16,
    fontweight="bold"
)

plt.xlim(1980, 2099)
plt.ylim(0, 100)
plt.xticks(np.arange(1980, 2100, 10))
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(
        output_folder,
        "BCSD5_All_Thresholds_Exceedance_7yr_Moving_Average.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

# Use close() instead of show() for non-interactive environments
plt.close()
