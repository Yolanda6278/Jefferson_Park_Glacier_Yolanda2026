import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================
# 1. FILE PATHS AND SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

PRISM_FILE = BASE_DIR / "PRISM_ppt_tmin_tmean_tmax_Preliminary_800m_197901_202610_44.6841_-121.8070.csv"

OUTLIER_YEARS = [1991, 2015, 2023]

# Seasonal definitions:
# Summer = June-August of the target year
# Winter = December of the previous year + January-February of target year
# This assigns DJF winter to the year containing January and February,
# consistent with the water-year label used in the main analysis.

BASELINE_START = 1991
BASELINE_END = 2020

OUTPUT_DIR = BASE_DIR / "Outlier_Seasonal_Temperature"
OUTPUT_DIR.mkdir(exist_ok=True)


# ============================================================
# 2. READ PRISM DATA
# ============================================================

climate = pd.read_csv(PRISM_FILE, skiprows=10)
climate.columns = climate.columns.str.strip()

climate = climate.rename(columns={
    "Date": "Date",
    "ppt (mm)": "Precipitation",
    "tmin (degrees C)": "Tmin",
    "tmean (degrees C)": "Tmean",
    "tmax (degrees C)": "Tmax"
})

climate["Date"] = pd.to_datetime(
    climate["Date"], format="%Y-%m", errors="coerce"
)

for col in ["Precipitation", "Tmin", "Tmean", "Tmax"]:
    climate[col] = pd.to_numeric(climate[col], errors="coerce")

climate = climate.dropna(subset=["Date", "Tmean"]).copy()
climate["Year"] = climate["Date"].dt.year
climate["Month"] = climate["Date"].dt.month

print(f"PRISM data loaded: {climate['Date'].min()} to {climate['Date'].max()}")


# ============================================================
# 3. CALCULATE SEASONAL MEAN AND MONTHLY TEMPERATURE RANGE
# ============================================================

# Summer: June, July, August of the target year
summer = climate.loc[climate["Month"].isin([6, 7, 8])].copy()
summer_stats = summer.groupby("Year").agg(
    Summer_Tmean=("Tmean", "mean"),
    Summer_Min=("Tmean", "min"),
    Summer_Max=("Tmean", "max"),
    Summer_Months=("Tmean", "count")
)
summer_stats.loc[summer_stats["Summer_Months"] != 3,
                 ["Summer_Tmean", "Summer_Min", "Summer_Max"]] = np.nan

# Winter (DJF): December of previous year + January and February of target year.
# December is assigned to the following winter year.
climate["Winter_Year"] = climate["Year"]
climate.loc[climate["Month"] == 12, "Winter_Year"] += 1

winter = climate.loc[climate["Month"].isin([12, 1, 2])].copy()
winter_stats = winter.groupby("Winter_Year").agg(
    Winter_Tmean=("Tmean", "mean"),
    Winter_Min=("Tmean", "min"),
    Winter_Max=("Tmean", "max"),
    Winter_Months=("Tmean", "count")
)
winter_stats.loc[winter_stats["Winter_Months"] != 3,
                 ["Winter_Tmean", "Winter_Min", "Winter_Max"]] = np.nan
winter_stats.index.name = "Year"

# Combine seasonal results
seasonal = summer_stats.join(winter_stats, how="outer")
seasonal.index.name = "Year"

# Baseline seasonal means (1991-2020)
summer_baseline = seasonal.loc[
    BASELINE_START:BASELINE_END, "Summer_Tmean"
].mean()

winter_baseline = seasonal.loc[
    BASELINE_START:BASELINE_END, "Winter_Tmean"
].mean()

seasonal["Summer_Anomaly"] = seasonal["Summer_Tmean"] - summer_baseline
seasonal["Winter_Anomaly"] = seasonal["Winter_Tmean"] - winter_baseline

# Select target years
results = seasonal.loc[OUTLIER_YEARS].copy()
results.index.name = "Year"

print("\\nSeasonal temperatures and monthly ranges for selected outlier years:")
print(results[[
    "Summer_Min", "Summer_Tmean", "Summer_Max", "Summer_Anomaly",
    "Winter_Min", "Winter_Tmean", "Winter_Max", "Winter_Anomaly"
]].round(3))


# ============================================================
# 3B. CALCULATE ANNUAL AND NOVEMBER-APRIL PRECIPITATION
# ============================================================

# Annual precipitation: January-December total and monthly range/mean
annual_precip = climate.groupby("Year").agg(
    Annual_Total=("Precipitation", "sum"),
    Annual_Monthly_Mean=("Precipitation", "mean"),
    Annual_Monthly_Min=("Precipitation", "min"),
    Annual_Monthly_Max=("Precipitation", "max"),
    Annual_Months=("Precipitation", "count")
)
annual_precip.loc[annual_precip["Annual_Months"] != 12,
                  ["Annual_Total", "Annual_Monthly_Mean",
                   "Annual_Monthly_Min", "Annual_Monthly_Max"]] = np.nan

# November of the previous year through April of the target year
climate["NovApr_Year"] = climate["Year"]
climate.loc[climate["Month"].isin([11, 12]), "NovApr_Year"] += 1

nov_apr = climate.loc[climate["Month"].isin([11, 12, 1, 2, 3, 4])].copy()
nov_apr_precip = nov_apr.groupby("NovApr_Year").agg(
    NovApr_Total=("Precipitation", "sum"),
    NovApr_Monthly_Mean=("Precipitation", "mean"),
    NovApr_Monthly_Min=("Precipitation", "min"),
    NovApr_Monthly_Max=("Precipitation", "max"),
    NovApr_Months=("Precipitation", "count")
)
nov_apr_precip.loc[nov_apr_precip["NovApr_Months"] != 6,
                    ["NovApr_Total", "NovApr_Monthly_Mean",
                     "NovApr_Monthly_Min", "NovApr_Monthly_Max"]] = np.nan
nov_apr_precip.index.name = "Year"

precip_results = annual_precip.join(nov_apr_precip, how="outer")
precip_results = precip_results.loc[OUTLIER_YEARS].copy()
precip_results.index.name = "Year"

# 1991-2020 baseline means of accumulated precipitation
annual_precip_baseline = annual_precip.loc[
    BASELINE_START:BASELINE_END, "Annual_Total"
].mean()

nov_apr_precip_baseline = nov_apr_precip.loc[
    BASELINE_START:BASELINE_END, "NovApr_Total"
].mean()

print(f"\\n1991-2020 annual precipitation mean: {annual_precip_baseline:.1f} mm")
print(f"1991-2020 November-April precipitation mean: {nov_apr_precip_baseline:.1f} mm")

print("\\nAnnual and November-April precipitation statistics:")
print(precip_results.round(2))


# ============================================================
# 4. EXPORT TABLE
# ============================================================

csv_file = OUTPUT_DIR / "Outlier_Years_Summer_Winter_Temperature.csv"
results.to_csv(csv_file)

print(f"\\nCSV saved to:\\n{csv_file}")

precip_csv = OUTPUT_DIR / "Outlier_Years_Annual_NovApr_Precipitation.csv"
precip_results.to_csv(precip_csv)
print(f"Precipitation CSV saved to:\\n{precip_csv}")


# ============================================================
# 5. PLOT SEASONAL TEMPERATURE RANGE + MEAN
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

plot_specs = [
    ("Summer_Tmean", "Summer_Min", "Summer_Max", summer_baseline,
     "Summer (JJA)", axes[0], "#DD5D5D"),
    ("Winter_Tmean", "Winter_Min", "Winter_Max", winter_baseline,
     "Winter (DJF)", axes[1], "#3A7FED")
]

x = np.arange(len(OUTLIER_YEARS))

for mean_col, min_col, max_col, baseline, title, ax, color in plot_specs:
    means = results[mean_col].to_numpy()
    minimums = results[min_col].to_numpy()
    maximums = results[max_col].to_numpy()

    # Vertical range: minimum to maximum monthly mean temperature.
    # Mean seasonal temperature is shown as a filled circle.
    lower_errors = means - minimums
    upper_errors = maximums - means

    ax.errorbar(
        x, means,
        yerr=[lower_errors, upper_errors],
        fmt="o",
        markersize=9,
        markerfacecolor=color,
        markeredgecolor="black",
        markeredgewidth=0.8,
        ecolor=color,
        elinewidth=4,
        capsize=7,
        capthick=2,
        color=color,
        zorder=3,
        label="Seasonal mean (dot) + monthly range"
    )

    # 1991-2020 seasonal mean baseline
    ax.axhline(
        baseline,
        color="black",
        linestyle="--",
        linewidth=1.5,
        label=f"1991–2020 mean ({baseline:.1f} °C)"
    )

    ax.axhline(
        0,
        color="black",
        linestyle="-",
        linewidth=2.5,
        zorder=2
    )

    # Label the seasonal mean next to each dot
    for xi, mean in zip(x, means):
        if pd.notna(mean):
            ax.annotate(
                f"{mean:.1f}°C",
                (xi, mean),
                xytext=(8, 7),
                textcoords="offset points",
                ha="left",
                va="bottom",
                fontsize=10
            )

    ax.set_xticks(x)
    ax.set_xticklabels(OUTLIER_YEARS)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylabel("Mean Temperature (°C)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9)

# Shared y-axis limits
axes[0].set_ylim(-7.5, 15)

fig.suptitle(
    "Summer and Winter Temperatures in WYA-Anomaly Outlier Years",
    fontsize=15,
    fontweight="bold"
)

plt.tight_layout()

plot_file = OUTPUT_DIR / "Outlier_Years_Summer_Winter_Temperature_Range_Mean.png"
plt.savefig(plot_file, dpi=300, bbox_inches="tight")
plt.show()

print(f"\\nFigure saved to:\\n{plot_file}")


# ============================================================
# 6. PLOT ANNUAL AND NOVEMBER-APRIL PRECIPITATION TOTALS

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

precip_plot_specs = [
    ("Annual_Total", annual_precip_baseline,
     "Annual precipitation (Jan-Dec)", axes[0]),
    ("NovApr_Total", nov_apr_precip_baseline,
     "November-April precipitation", axes[1])
]

light_blue = "#9CCFEA"
x = np.arange(len(OUTLIER_YEARS))

# The precipitation totals are much larger than 1000 mm.
# Set a shared y-axis limit based on all plotted totals and baseline means.
all_precip_values = []
for total_col, baseline, _, _ in precip_plot_specs:
    all_precip_values.extend(precip_results[total_col].dropna().tolist())
    all_precip_values.append(baseline)

y_max = np.ceil(max(all_precip_values) * 1.15 / 500) * 500

for total_col, baseline, title, ax in precip_plot_specs:
    totals = precip_results[total_col].to_numpy()

    ax.scatter(
        x, totals,
        s=100,
        color=light_blue,
        edgecolor="black",
        linewidth=0.8,
        zorder=3,
        label="Total precipitation"
    )

    # 1991-2020 mean total precipitation
    ax.axhline(
        baseline,
        color="black",
        linestyle="--",
        linewidth=1.5,
        label=f"1991–2020 mean ({baseline:.0f} mm)"
    )

    for xi, total in zip(x, totals):
        if pd.notna(total):
            ax.annotate(
                f"{total:.0f} mm",
                (xi, total),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=10
            )

    ax.set_xticks(x)
    ax.set_xticklabels(OUTLIER_YEARS)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylabel("Precipitation Total (mm)")
    ax.set_ylim(0, y_max)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9)

fig.suptitle(
    "Precipitation in WYA-Anomaly Outlier Years",
    fontsize=15,
    fontweight="bold"
)

plt.tight_layout()

precip_plot_file = OUTPUT_DIR / "Outlier_Years_Annual_NovApr_Precipitation_Totals.png"
plt.savefig(precip_plot_file, dpi=300, bbox_inches="tight")
plt.show()

print(f"\\nPrecipitation figure saved to:\\n{precip_plot_file}")
