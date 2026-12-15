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

output_folder = BASE_DIR / "output_exceedance_sensitivity_test_v4"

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
# 14. PLOT PRISM VS BCSD5 HISTORICAL TEMPERATURE ANOMALIES
# ============================================================

import matplotlib.pyplot as plt

plt.figure(figsize=(12, 6))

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

plt.axhline(
    0,
    color="gray",
    linestyle="--",
    linewidth=1
)

plt.xlabel("Water Year", fontsize=12)

plt.ylabel(
    "Temperature Anomaly (°C)",
    fontsize=12
)

plt.title(
    "PRISM vs BCSD5 Historical Temperature Anomalies",
    fontsize=16,
    fontweight="bold"
)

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
    "Low threshold (-0.466°C)": -0.466,
    "Central threshold (+0.351°C)": 0.351,
    "High threshold (+1.168°C)": 1.168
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
# Save exceedance percentages
# ------------------------------------------------------------

exceedance_percentage.to_csv(
    os.path.join(
        output_folder,
        "BCSD5_Annual_Temperature_Threshold_Exceedance.csv"
    )
)

# ============================================================
# 20. PLOT TEMPERATURE THRESHOLD EXCEEDANCE BY RCP
# ============================================================

# ------------------------------------------------------------
# Define thresholds
# ------------------------------------------------------------

thresholds = {
    "-0.466°C": -0.466,
    "+0.351°C": 0.351,
    "+1.168°C": 1.168
}

threshold_colors = {
    "-0.466°C": "#287C8E",
    "+0.351°C": "#E5B04A",
    "+1.168°C": "#D18445"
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




# ============================================================
# 21. THREE METHODS FOR IDENTIFYING THE 60% EXCEEDANCE YEAR
# ============================================================

# The percentage is calculated from the number of BCSD5 models exceeding
# each temperature threshold. Temperature time series are NOT smoothed.
#
# Criterion 1:
# First year of a run of 10 consecutive years in which >=60% of models
# exceed the threshold.
#
# Criterion 2:
# First year from which the percentage never falls below 60% again
# through the end of the projection period.
#
# Criterion 3:
# Apply a centred 7-year rolling mean to the annual percentage of models
# exceeding the threshold, then identify the first year when the smoothed
# percentage reaches >=60%. This is smoothing of the percentage series,
# not of the temperature series.

target_percentage = 60
required_consecutive_years = 10
rolling_window = 7

def first_10_consecutive_year_crossing(series, target=60, n_years=10):
    """Return the first year of n consecutive annual values >= target."""
    series = series.dropna().sort_index()

    for year in series.index:
        expected_years = list(range(int(year), int(year) + n_years))
        values = series.reindex(expected_years)

        if len(values) == n_years and values.notna().all() and (values >= target).all():
            return int(year)

    return None


def first_permanent_crossing_year(series, target=60):
    """Return first year after which all remaining annual values stay >= target."""
    series = series.dropna().sort_index()

    for year in series.index:
        remaining = series.loc[year:]

        if len(remaining) > 0 and (remaining >= target).all():
            return int(year)

    return None


def first_smoothed_crossing_year(series, target=60, window=7):
    """Return first year centred rolling-mean percentage reaches target."""
    smoothed = series.sort_index().rolling(
        window=window,
        center=True,
        min_periods=window
    ).mean().dropna()

    crossed = smoothed[smoothed >= target]

    if crossed.empty:
        return None

    return int(crossed.index[0])


criteria = {
    "10 consecutive years": first_10_consecutive_year_crossing,
    "Permanent exceedance (never falls below 60% again)": first_permanent_crossing_year,
    "7-year smoothed exceedance percentage": first_smoothed_crossing_year
}

# Store all crossing years in one summary table.
crossing_results = []

rcp_order = ["RCP 2.6", "RCP 4.5", "RCP 6.0", "RCP 8.5"]

for rcp_name in rcp_order:
    models = rcp_groups[rcp_name]
    n_models = len(models)

    if n_models == 0:
        print(f"WARNING: No projections identified for {rcp_name}; skipping.")
        continue

    rcp_temperature = wya_calibrated_anomaly[models]

    # Calculate annual percentage of models exceeding each threshold.
    # This is the only series that is smoothed for Criterion 3.
    rcp_exceedance = pd.DataFrame(index=rcp_temperature.index)

    for threshold_label, threshold_value in thresholds.items():
        rcp_exceedance[threshold_label] = (
            (rcp_temperature > threshold_value).sum(axis=1) / n_models * 100
        )

    # Calculate each criterion independently for every threshold.
    for threshold_label in thresholds.keys():
        annual_percentage = rcp_exceedance[threshold_label]
        smoothed_percentage = annual_percentage.rolling(
            window=rolling_window,
            center=True,
            min_periods=rolling_window
        ).mean()

        for criterion_name, crossing_function in criteria.items():
            if criterion_name.startswith("Criterion 3"):
                crossing_year = crossing_function(
                    annual_percentage,
                    target=target_percentage,
                    window=rolling_window
                )
            elif criterion_name.startswith("Criterion 1"):
                crossing_year = crossing_function(
                    annual_percentage,
                    target=target_percentage,
                    n_years=required_consecutive_years
                )
            else:
                crossing_year = crossing_function(
                    annual_percentage,
                    target=target_percentage
                )

            crossing_results.append({
                "RCP": rcp_name,
                "Threshold": threshold_label,
                "Method": criterion_name,
                "Crossing year": crossing_year
            })

            print(
                f"{rcp_name} | {threshold_label} | {criterion_name}: "
                f"{crossing_year if crossing_year is not None else 'No crossing'}"
            )

# Export crossing-year results.
crossing_results_df = pd.DataFrame(crossing_results)
crossing_results_df.to_csv(
    os.path.join(output_folder, "BCSD5_60percent_crossing_years_three_criteria.csv"),
    index=False
)

# Create three separate 2x2 RCP figures.
# All three figures retain the formatting of the previous
# BCSD5_RCP_Temperature_Threshold_Exceedance_60percent figure.

figure_settings = [
    {
        "method": "10 consecutive years",
        "title": "Future Projection (10 consecutive years)",
        "filename": "BCSD5_Future_Projection_10_Consecutive_Years.png"
    },
    {
        "method": "Permanent exceedance (never falls below 60% again)",
        "title": "Future Projection (permanent 60% exceedance)",
        "filename": "BCSD5_Future_Projection_Permanent_60_Percent_Exceedance.png"
    },
    {
        "method": "7-year smoothed exceedance percentage",
        "title": "Future Projection (7-year smoothed exceedance percentage)",
        "filename": "BCSD5_Future_Projection_7_Year_Smoothed_Exceedance_Percentage.png"
    }
]

for figure_setting in figure_settings:

    method_name = figure_setting["method"]

    fig, axes = plt.subplots(
        2, 2,
        figsize=(14, 10),
        sharex=True,
        sharey=True
    )

    axes = axes.flatten()

    for ax, rcp_name in zip(axes, rcp_order):

        models = rcp_groups[rcp_name]
        n_models = len(models)

        if n_models == 0:
            ax.set_visible(False)
            continue

        # Temperature data for this RCP
        rcp_temperature = wya_calibrated_anomaly[models]

        # Calculate annual percentage of models exceeding each threshold
        rcp_exceedance = pd.DataFrame(index=rcp_temperature.index)

        for threshold_label, threshold_value in thresholds.items():

            rcp_exceedance[threshold_label] = (
                (rcp_temperature > threshold_value).sum(axis=1)
                / n_models
                * 100
            )

        # Plot each temperature threshold
        for threshold_label in thresholds.keys():

            annual_percentage = rcp_exceedance[threshold_label]

            # For the third method, smooth the percentage series only.
            if method_name == "7-year smoothed exceedance percentage":

                plotted_percentage = annual_percentage.rolling(
                    window=rolling_window,
                    center=True,
                    min_periods=rolling_window
                ).mean()

                line_label = f"{threshold_label} (7-year rolling mean)"

            else:

                plotted_percentage = annual_percentage
                line_label = threshold_label

            ax.plot(
                plotted_percentage.index,
                plotted_percentage,
                color=threshold_colors[threshold_label],
                linewidth=1.8,
                label=line_label
            )

            # Determine crossing year using the selected method.
            if method_name == "10 consecutive years":

                crossing_year = first_10_consecutive_year_crossing(
                    annual_percentage,
                    target=target_percentage,
                    n_years=required_consecutive_years
                )

            elif method_name == "Permanent exceedance (never falls below 60% again)":

                crossing_year = first_permanent_crossing_year(
                    annual_percentage,
                    target=target_percentage
                )

            else:

                crossing_year = first_smoothed_crossing_year(
                    annual_percentage,
                    target=target_percentage,
                    window=rolling_window
                )

            # Mark the identified year at the 60% reference level.
            if crossing_year is not None:

                ax.scatter(
                    crossing_year,
                    target_percentage,
                    color=threshold_colors[threshold_label],
                    edgecolor="black",
                    s=65,
                    zorder=5
                )

                ax.annotate(
                    str(crossing_year),
                    xy=(crossing_year, target_percentage),
                    xytext=(0, 10),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9,
                    fontweight="bold",
                    color="black"
                )

                print(
                    f"{rcp_name} | {threshold_label} | {method_name}: "
                    f"{crossing_year}"
                )

            else:

                print(
                    f"{rcp_name} | {threshold_label} | {method_name}: "
                    "No crossing year"
                )

        # 60% reference line
        ax.axhline(
            target_percentage,
            color="black",
            linestyle="--",
            linewidth=1,
            alpha=0.7
        )

        # Panel subtitle
        ax.set_title(
            f"{rcp_name} Models Exceeding Temperature Thresholds",
            fontsize=14,
            fontweight="bold"
        )

        # Match the axis limits and tick spacing of the previous
        # BCSD5_RCP_Temperature_Threshold_Exceedance_60percent figure.
        ax.set_xlim(1970, 2110)
        ax.set_ylim(-5, 105)

        ax.set_xticks(
            np.arange(1980, 2101, 20)
        )

        ax.set_yticks(
            np.arange(0, 101, 20)
        )

        ax.grid(alpha=0.3)

        ax.legend(
            loc="upper left",
            fontsize=9,
            title="Temperature threshold"
        )

    # Shared axis labels
    fig.supxlabel(
        "Water Year",
        fontsize=13
    )

    fig.supylabel(
        "Percentage of Models Exceeding Threshold (%)",
        fontsize=13
    )

    # Main figure title
    fig.suptitle(
        figure_setting["title"],
        fontsize=16,
        fontweight="bold"
    )

    plt.tight_layout(
        rect=[0, 0, 1, 0.95]
    )

    plt.savefig(
        os.path.join(
            output_folder,
            figure_setting["filename"]
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

# ============================================================
# 22. CRITERION 1 SENSITIVITY TEST (60%, 67%, 75%, 95%)
#     Jefferson Park Glacier
# ============================================================

# Sensitivity analysis is applied ONLY to Criterion 1:
# at least X% of models exceed the temperature threshold
# for 10 consecutive years.
#
# The original 60% criterion is retained as the baseline.
# The permanent-exceedance and 7-year-smoothed criteria above
# remain unchanged at 60%.

sensitivity_percentages = [60, 67, 75, 95]

sensitivity_results = []

for rcp_name in rcp_order:
    models = rcp_groups[rcp_name]
    n_models = len(models)

    if n_models == 0:
        print(f"WARNING: No projections identified for {rcp_name}; skipping sensitivity test.")
        continue

    rcp_temperature = wya_calibrated_anomaly[models]

    for threshold_label, threshold_value in thresholds.items():

        # Annual percentage of models exceeding this temperature threshold.
        # Temperature projections themselves are NOT smoothed.
        annual_percentage = (
            (rcp_temperature > threshold_value).sum(axis=1)
            / n_models * 100
        )

        for model_percentage in sensitivity_percentages:

            onset_year = first_10_consecutive_year_crossing(
                annual_percentage,
                target=model_percentage,
                n_years=required_consecutive_years
            )

            sensitivity_results.append({
                "Dataset": "Jefferson Park Glacier",
                "RCP": rcp_name,
                "Temperature threshold": threshold_label,
                "Model-percentage criterion": model_percentage,
                "Onset year": onset_year
            })

            print(
                f"Sensitivity | {rcp_name} | {threshold_label} | "
                f"{model_percentage}% | "
                f"{onset_year if onset_year is not None else 'No crossing'}"
            )

sensitivity_results_df = pd.DataFrame(sensitivity_results)

sensitivity_csv = os.path.join(
    output_folder,
    "Jefferson_Park_Criterion1_Sensitivity_Results.csv"
)

sensitivity_results_df.to_csv(sensitivity_csv, index=False)


# ============================================================
# 23. PLOT SENSITIVITY RANGES BY MODEL-PERCENTAGE CRITERION
# ============================================================

# Each panel represents one RCP.
# Y-axis: model-percentage criterion (60%, 67%, 75%, 95%).
# X-axis: projected onset year.
#
# Each horizontal range spans the onset years for the lower and
# higher temperature thresholds. The diamond marks the primary
# temperature threshold (+0.351°C).
#
# Temperature thresholds:
#   Lower:   -0.466°C
#   Primary: +0.351°C
#   Higher:  +1.168°C
#
# On an increasing year axis, the earlier onset year is plotted
# on the left and the later onset year on the right. The endpoints
# are identified in the shared legend.

from matplotlib.lines import Line2D

lower_threshold_label = "-0.466°C"
primary_threshold_label = "+0.351°C"
higher_threshold_label = "+1.168°C"

# Confirm that the expected three thresholds are available.
required_threshold_labels = [
    lower_threshold_label,
    primary_threshold_label,
    higher_threshold_label
]

missing_threshold_labels = [
    label for label in required_threshold_labels
    if label not in thresholds
]

if missing_threshold_labels:
    raise ValueError(
        f"Missing temperature thresholds required for sensitivity plot: "
        f"{missing_threshold_labels}"
    )

fig, axes = plt.subplots(
    2, 2,
    figsize=(12, 8.5),
    sharex=True,
    sharey=True
)

axes = axes.flatten()

# Four model-percentage criteria, shown from highest at the top
# to lowest at the bottom.
y_positions = {
    95: 3,
    75: 2,
    67: 1,
    60: 0
}

# Plot styling.
range_colour = "#C7CDD2"
primary_colour = "#202A44"
lower_endpoint_colour = "#00A6D6"
higher_endpoint_colour = "#F07818"

for ax, rcp_name in zip(axes, rcp_order):

    rcp_results = sensitivity_results_df[
        sensitivity_results_df["RCP"] == rcp_name
    ]

    for model_percentage in sensitivity_percentages:

        y = y_positions[model_percentage]

        percentage_results = rcp_results[
            rcp_results["Model-percentage criterion"] == model_percentage
        ]

        years_by_threshold = {
            row["Temperature threshold"]: row["Onset year"]
            for _, row in percentage_results.iterrows()
        }

        lower_year = years_by_threshold.get(lower_threshold_label)
        primary_year = years_by_threshold.get(primary_threshold_label)
        higher_year = years_by_threshold.get(higher_threshold_label)

        valid_endpoint_years = [
            int(year)
            for year in [lower_year, higher_year]
            if pd.notna(year)
        ]

        # Draw the range between the two end-member temperature thresholds.
        # Sort endpoints by calendar year so the bar is always drawn
        # from the earlier year (left) to the later year (right).
        if len(valid_endpoint_years) == 2:

            left_year = min(valid_endpoint_years)
            right_year = max(valid_endpoint_years)

            ax.plot(
                [left_year, right_year],
                [y, y],
                color=range_colour,
                linewidth=7,
                solid_capstyle="butt",
                zorder=2
            )

            # Endpoint caps.
            ax.plot(
                [left_year, left_year],
                [y - 0.11, y + 0.11],
                color=range_colour,
                linewidth=2.6,
                zorder=3
            )
            ax.plot(
                [right_year, right_year],
                [y - 0.11, y + 0.11],
                color=range_colour,
                linewidth=2.6,
                zorder=3
            )

            # Identify the endpoint years with small coloured markers.
            # The legend explains which temperature thresholds these represent.
            if pd.notna(lower_year):
                ax.scatter(
                    int(lower_year), y,
                    marker="|",
                    s=210,
                    color=lower_endpoint_colour,
                    linewidth=3,
                    zorder=4
                )

            if pd.notna(higher_year):
                ax.scatter(
                    int(higher_year), y,
                    marker="|",
                    s=210,
                    color=higher_endpoint_colour,
                    linewidth=3,
                    zorder=4
                )

        elif len(valid_endpoint_years) == 1:
            # Only one endpoint threshold has a crossing year.
            # Colour the dot according to which temperature threshold
            # it represents, rather than using an unexplained grey dot.
            if pd.notna(lower_year):
                single_endpoint_colour = lower_endpoint_colour
            else:
                single_endpoint_colour = higher_endpoint_colour

            ax.scatter(
                valid_endpoint_years[0], y,
                marker="|",
                s=230,
                color=single_endpoint_colour,
                linewidth=3.2,
                zorder=4
            )

        # Mark the primary temperature threshold year.
        if pd.notna(primary_year):
            ax.scatter(
                int(primary_year),
                y,
                marker="D",
                s=75,
                facecolor="white",
                edgecolor=primary_colour,
                linewidth=1.4,
                zorder=5
            )

        # Annotate missing threshold crossings without inventing a year.
        missing_labels = [
            label for label in required_threshold_labels
            if pd.isna(years_by_threshold.get(label))
        ]

        if missing_labels:
            short_names = {
                lower_threshold_label: "Low",
                primary_threshold_label: "Central",
                higher_threshold_label: "High"
            }
            missing_text = ", ".join(
                short_names[label] for label in missing_labels
            )

            ax.annotate(
                f"No crossing: {missing_text}",
                xy=(0.985, y),
                xycoords=("axes fraction", "data"),
                ha="right",
                va="center",
                fontsize=8,
                color="dimgray"
            )

    ax.set_title(
        rcp_name,
        fontsize=13,
        fontweight="bold"
    )

    ax.set_yticks([3, 2, 1, 0])
    ax.set_yticklabels(["95%", "75%", "67%", "60%"])
    ax.set_ylim(-0.55, 3.55)

    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    ax.set_xlim(1970, 2100)
    ax.set_xticks(np.arange(1980, 2101, 20))

fig.supxlabel(
    "Projected Onset Year",
    fontsize=12,
    fontweight="bold",
    y=0.13
)

fig.supylabel(
    "Model-Percentage Criterion",
    fontsize=12,
    fontweight="bold",
    x=0.035
)

fig.suptitle(
    "Jefferson Park Glacier: Projection Sensitivity",
    fontsize=15,
    fontweight="bold",
    y=0.97
)

# One shared legend for the whole figure.
legend_handles = [
    Line2D(
        [0], [0],
        color=lower_endpoint_colour,
        marker="|",
        linewidth=0,
        markersize=13,
        markeredgewidth=2,
        label="Lower temperature threshold (-0.466°C)"
    ),
    Line2D(
        [0], [0],
        color=primary_colour,
        marker="D",
        linestyle="None",
        markerfacecolor="white",
        markersize=7,
        label="Central temperature threshold (+0.351°C)"
    ),
    Line2D(
        [0], [0],
        color=higher_endpoint_colour,
        marker="|",
        linewidth=0,
        markersize=13,
        markeredgewidth=2,
        label="Higher temperature threshold (+1.168°C)"
    )
]

fig.legend(
    handles=legend_handles,
    loc="lower center",
    ncol=3,
    frameon=False,
    bbox_to_anchor=(0.5, 0.055),
    fontsize=9
)

plt.tight_layout(
    rect=[0.05, 0.16, 1, 0.92]
)

sensitivity_plot = os.path.join(
    output_folder,
    "Jefferson_Park_Criterion1_Sensitivity_Range.png"
)

plt.savefig(
    sensitivity_plot,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nJefferson Park Criterion 1 sensitivity analysis completed.")
print("Results CSV:", sensitivity_csv)
print("Sensitivity range plot:", sensitivity_plot)
