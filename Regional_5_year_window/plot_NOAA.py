import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend; figures are saved to PNG files.
import matplotlib.pyplot as plt
from pathlib import Path


# ============================================================
# 1. FILE PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR

OUT_DIR = BASE_DIR / "output_NOAA_data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

files = {
    "Summer Temperature":
        DATA_DIR / "May_October_6month_temp_ave_1895_2026(F).txt",

    "Annual Temperature (Nov-Oct)":
        DATA_DIR / "northern_cascades_Nov_Oct_12month_temp_1895_2026(F).txt",

    "Winter Precipitation":
        DATA_DIR / "Nov_April_precipitation(in)_1895_2026.txt",

    "Water Year Temperature (Oct-Sep)":
        DATA_DIR / "Oct_Sep_12month_temp(F)_1895_2026.txt"
}


# ============================================================
# 2. SETTINGS
# ============================================================

# Temperature anomaly baseline
BASELINE_START = 1991
BASELINE_END = 2020

# Highlighted climate transition period
TRANSITION_START = 2015
TRANSITION_END = 2020

# Recent period corresponding to glacier observations
RECENT_START = 1985
RECENT_END = 2026

# Centred rolling mean
ROLLING_WINDOW = 7


# ============================================================
# 3. READ AND PREPARE NOAA DATA
# ============================================================

def read_noaa_data(filepath):
    """Read NOAA CSV-style text file and extract annual values."""

    df = pd.read_csv(
        filepath,
        comment="#",
        skipinitialspace=True
    )

    df.columns = df.columns.str.strip()

    # NOAA Date is in YYYYMM format. Extract the year.
    df["Date"] = df["Date"].astype(str).str.strip()
    df["Year"] = pd.to_numeric(
        df["Date"].str[:4],
        errors="coerce"
    )

    df["Value"] = pd.to_numeric(
        df["Value"],
        errors="coerce"
    )

    df = df.dropna(subset=["Year", "Value"]).copy()
    df["Year"] = df["Year"].astype(int)

    # Keep one annual value per year if the source has multiple records.
    # For these seasonal NOAA files, the data are expected to be annual.
    df = df[["Year", "Value"]].sort_values("Year").reset_index(drop=True)

    return df


data = {}

for name, filepath in files.items():

    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    df = read_noaa_data(filepath)

    # Convert temperatures from Fahrenheit to Celsius.
    # Precipitation remains in inches.
    if "Temperature" in name:
        df["Value"] = (df["Value"] - 32) * 5 / 9

    # Calculate a centred 7-year rolling mean for the original annual values.
    df["Rolling_Mean"] = df["Value"].rolling(
        window=ROLLING_WINDOW,
        center=True,
        min_periods=ROLLING_WINDOW
    ).mean()

    data[name] = df

    print("\n================================")
    print(name)
    print("================================")
    print(df.head())

    print(
        f"Year range: {df['Year'].min()} - {df['Year'].max()}"
    )
    print(f"Number of observations: {len(df)}")


# ============================================================
# 4. PLOT SETTINGS
# ============================================================

plt.rcParams.update({
    "font.size": 11,
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
    "axes.linewidth": 1.2,
    "xtick.direction": "out",
    "ytick.direction": "out"
})

colors = {
    "Summer Temperature": "darkorange",
    "Annual Temperature (Nov-Oct)": "royalblue",
    "Winter Precipitation": "seagreen",
    "Water Year Temperature (Oct-Sep)": "firebrick"
}

units = {
    "Summer Temperature": "Temperature (°C)",
    "Annual Temperature (Nov-Oct)": "Temperature (°C)",
    "Winter Precipitation": "Precipitation (in)",
    "Water Year Temperature (Oct-Sep)": "Temperature (°C)"
}


# ============================================================
# 5. LINEAR TREND FUNCTION
# ============================================================

def add_linear_trend(ax, df, value_col="Value", label_unit=""):
    """
    Add a linear trend calculated from annual values (not rolling means).
    The slope shown in the legend is expressed per decade.
    """

    trend_df = df.dropna(subset=["Year", value_col]).copy()

    x = trend_df["Year"].to_numpy(dtype=float)
    y = trend_df[value_col].to_numpy(dtype=float)

    if len(x) < 2:
        return

    slope, intercept = np.polyfit(x, y, 1)
    trend = slope * x + intercept
    slope_decade = slope * 10

    ax.plot(
        x,
        trend,
        color="grey",
        linestyle="--",
        linewidth=2,
        label=f"Linear trend ({slope_decade:+.2f} {label_unit}/decade)",
        zorder=3
    )


# ============================================================
# 6. GENERAL CLIMATE PLOTTING FUNCTION
# ============================================================

def plot_climate(ax, name, start_year, end_year):

    df = data[name].copy()
    df = df[
        (df["Year"] >= start_year) &
        (df["Year"] <= end_year)
    ].copy()

    # Annual observations
    ax.plot(
        df["Year"],
        df["Value"],
        color=colors[name],
        linewidth=0.9,
        marker="o",
        markersize=2.0,
        alpha=0.45,
        label="Annual values",
        zorder=2
    )

    # Centred 7-year rolling mean
    ax.plot(
        df["Year"],
        df["Rolling_Mean"],
        color=colors[name],
        linewidth=2.5,
        label=f"{ROLLING_WINDOW}-year rolling mean",
        zorder=4
    )

    # Linear trend based on annual values
    trend_unit = "°C" if "Temperature" in name else "in"
    add_linear_trend(
        ax,
        df,
        value_col="Value",
        label_unit=trend_unit
    )

    # Highlight 2015-2020
    ax.axvspan(
        TRANSITION_START,
        TRANSITION_END,
        color="grey",
        alpha=0.18,
        label="2015-2020 window",
        zorder=0
    )

    ax.set_xlim(start_year, end_year)
    ax.set_ylabel(units[name], fontweight="bold")
    ax.set_xlabel("Year", fontweight="bold")
    ax.set_title(name, fontsize=12, pad=10)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best", fontsize=9, frameon=True)


# ============================================================
# 7. FIGURE 1: HISTORICAL CLIMATE TRENDS (1895-2026)
# ============================================================

fig, axes = plt.subplots(2, 2, figsize=(15, 10))
axes = axes.flatten()

for ax, name in zip(axes, files.keys()):
    plot_climate(ax, name, 1895, 2026)

fig.suptitle(
    "Historical Regional Climate Trends (1895-2026)",
    fontsize=17,
    fontweight="bold",
    y=1.02
)

plt.tight_layout()
fig.savefig(
    OUT_DIR / "Historical_Climate_1895_2026.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close(fig)


# ============================================================
# 8. FIGURE 2: RECENT CLIMATE TRENDS (1985-2026)
# ============================================================

fig, axes = plt.subplots(2, 2, figsize=(15, 10))
axes = axes.flatten()

for ax, name in zip(axes, files.keys()):
    plot_climate(ax, name, RECENT_START, RECENT_END)

fig.suptitle(
    "Regional Climate Variability (1985-2026)",
    fontsize=17,
    fontweight="bold",
    y=1.02
)

plt.tight_layout()
fig.savefig(
    OUT_DIR / "Recent_Climate_1985_2026.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close(fig)


# ============================================================
# 9. FIGURE 3: TEMPERATURE ANOMALIES (1985-2026)
# Baseline: 1991-2020
# ============================================================

temperature_variables = [
    "Summer Temperature",
    "Annual Temperature (Nov-Oct)",
    "Water Year Temperature (Oct-Sep)"
]

fig, axes = plt.subplots(
    3,
    1,
    figsize=(14, 12),
    sharex=True
)

anomaly_data = {}

for ax, name in zip(axes, temperature_variables):

    df = data[name].copy()

    # Calculate 1991-2020 baseline mean
    baseline_values = df.loc[
        (df["Year"] >= BASELINE_START) &
        (df["Year"] <= BASELINE_END),
        "Value"
    ]

    baseline = baseline_values.mean()

    if pd.isna(baseline):
        raise ValueError(
            f"No valid baseline data for {name} "
            f"between {BASELINE_START} and {BASELINE_END}."
        )

    # Calculate annual temperature anomalies
    df["Anomaly"] = df["Value"] - baseline

    # IMPORTANT: calculate the rolling mean of the anomaly series.
    # This creates the column used below in the anomaly plot.
    df["Anomaly_Rolling_Mean"] = df["Anomaly"].rolling(
        window=ROLLING_WINDOW,
        center=True,
        min_periods=ROLLING_WINDOW
    ).mean()

    anomaly_data[name] = df.copy()

    print(
        f"\n{name} - {BASELINE_START}-{BASELINE_END} mean: "
        f"{baseline:.2f} °C"
    )

    # Annual anomalies
    ax.plot(
        df["Year"],
        df["Anomaly"],
        color=colors[name],
        linewidth=0.9,
        marker="o",
        markersize=2.0,
        alpha=0.45,
        label="Annual anomaly",
        zorder=2
    )

    # 7-year centred rolling mean of anomalies
    ax.plot(
        df["Year"],
        df["Anomaly_Rolling_Mean"],
        color=colors[name],
        linewidth=2.5,
        label=f"{ROLLING_WINDOW}-year rolling mean",
        zorder=4
    )

    # Linear trend calculated from annual anomalies
    add_linear_trend(
        ax,
        df,
        value_col="Anomaly",
        label_unit="°C"
    )

    # Zero-anomaly reference line
    ax.axhline(
        0,
        color="black",
        linestyle="--",
        linewidth=1
    )

    # Highlight 2015-2020
    ax.axvspan(
        TRANSITION_START,
        TRANSITION_END,
        color="grey",
        alpha=0.18
    )

    ax.set_xlim(RECENT_START, RECENT_END)
    ax.set_ylabel("Temperature anomaly (°C)", fontweight="bold")
    ax.set_title(name, fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best", fontsize=9, frameon=True)

axes[-1].set_xlabel("Year", fontweight="bold")

fig.suptitle(
    "Regional Temperature Anomalies (1985-2026)\n"
    f"Baseline: {BASELINE_START}-{BASELINE_END}",
    fontsize=16,
    fontweight="bold",
    y=1.02
)

plt.tight_layout()
fig.savefig(
    OUT_DIR / "Temperature_Anomalies_1985_2026.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close(fig)


# ============================================================
# 10. PERIOD COMPARISON
# Uses annual values, not rolling means.
# ============================================================

periods = {
    "1985-2014": (1985, 2014),
    "2015-2020": (2015, 2020),
    "2021-2026": (2021, 2026)
}

summary = []

for name, df in data.items():

    for period, (start, end) in periods.items():

        subset = df[
            (df["Year"] >= start) &
            (df["Year"] <= end)
        ]

        summary.append({
            "Variable": name,
            "Period": period,
            "N": subset["Value"].count(),
            "Mean": subset["Value"].mean(),
            "SD": subset["Value"].std(),
            "Minimum": subset["Value"].min(),
            "Maximum": subset["Value"].max()
        })

summary_df = pd.DataFrame(summary)

print("\n========================================")
print("CLIMATE PERIOD COMPARISON")
print("========================================\n")
print(summary_df.round(2).to_string(index=False))

summary_df.to_csv(
    OUT_DIR / "Climate_Period_Comparison.csv",
    index=False
)


# ============================================================
# 11. TEMPERATURE ANOMALY PERIOD COMPARISON
# Uses annual anomalies, not rolling means.
# ============================================================

anomaly_summary = []

for name in temperature_variables:

    df = anomaly_data[name]

    for period, (start, end) in periods.items():

        subset = df[
            (df["Year"] >= start) &
            (df["Year"] <= end)
        ]

        anomaly_summary.append({
            "Variable": name,
            "Period": period,
            "N": subset["Anomaly"].count(),
            "Mean Anomaly (°C)": subset["Anomaly"].mean(),
            "SD (°C)": subset["Anomaly"].std(),
            "Minimum Anomaly (°C)": subset["Anomaly"].min(),
            "Maximum Anomaly (°C)": subset["Anomaly"].max()
        })

anomaly_summary_df = pd.DataFrame(anomaly_summary)

print("\n========================================")
print("TEMPERATURE ANOMALY PERIOD COMPARISON")
print("========================================\n")
print(anomaly_summary_df.round(2).to_string(index=False))

anomaly_summary_df.to_csv(
    OUT_DIR / "Temperature_Anomaly_Period_Comparison.csv",
    index=False
)


# ============================================================
# 12. SUMMARY
# ============================================================

print("\n========================================")
print("ANALYSIS COMPLETED")
print("========================================")
print(f"Output directory: {OUT_DIR}")
print("\nGenerated files:")
print("1. Historical_Climate_1895_2026.png")
print("2. Recent_Climate_1985_2026.png")
print("3. Temperature_Anomalies_1985_2026.png")
print("4. Climate_Period_Comparison.csv")
print("5. Temperature_Anomaly_Period_Comparison.csv")
print(f"Rolling mean: {ROLLING_WINDOW}-year centred window")
print(f"Temperature anomaly baseline: {BASELINE_START}-{BASELINE_END}")
