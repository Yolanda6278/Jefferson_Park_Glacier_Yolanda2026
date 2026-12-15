# ============================================================
# Mt. Jefferson Glacier
# AAR vs Seasonal / Monthly-Combination Temperature Regression
#
# Produces two 6-panel figures (2 columns x 3 rows):
# Figure 1: May/June-starting temperature windows
# Figure 2: July/August/September-starting temperature windows
#
# September-October and April-October are excluded.
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress
from pathlib import Path


# ============================================================
# 1. FILE PATHS AND SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

AAR_FILE = BASE_DIR / "AAR_interpolation_extrapolation_19Nov.csv"
PRISM_FILE = BASE_DIR / (
    "PRISM_ppt_tmin_tmean_tmax_Preliminary_800m_197901_202610_44.6841_-121.8070.csv"
)

OUTPUT_DIR = BASE_DIR / "output_final_month_combinations"
OUTPUT_DIR.mkdir(exist_ok=True)

BASELINE_START = 1991
BASELINE_END = 2020


# ============================================================
# 2. READ PRISM DATA
# ============================================================

climate = pd.read_csv(PRISM_FILE, skiprows=11)

climate.columns = [
    "Date",
    "Precipitation",
    "Tmin",
    "Tmean",
    "Tmax"
]

climate["Date"] = pd.to_datetime(climate["Date"], format="%Y-%m")

for col in ["Tmin", "Tmean", "Tmax"]:
    climate[col] = pd.to_numeric(climate[col], errors="coerce")

climate["Year"] = climate["Date"].dt.year
climate["Month"] = climate["Date"].dt.month
climate["Temperature"] = climate["Tmean"]

print("\n===== PRISM CLIMATE DATA =====")
print(climate.head())
print(
    "Climate period:",
    climate["Date"].min(),
    "to",
    climate["Date"].max()
)


# ============================================================
# 3. READ AAR DATA
# ============================================================

aar = pd.read_csv(AAR_FILE)
aar.columns = aar.columns.str.strip()

aar["YEAR"] = pd.to_numeric(aar["YEAR"], errors="coerce")
aar["AAR"] = pd.to_numeric(aar["AAR"], errors="coerce")

aar = aar.dropna(subset=["YEAR", "AAR"])
aar["Year"] = aar["YEAR"].astype(int)

aar = (
    aar[["Year", "AAR"]]
    .sort_values("Year")
    .drop_duplicates("Year", keep="last")
)

print("\n===== AAR DATA =====")
print(aar.head())
print("Missing AAR years:", sorted(set(range(1985, 2027)) - set(aar["Year"])))


# ============================================================
# 4. DEFINE THE 12 MONTH COMBINATIONS
# ============================================================

month_combinations = {
    "June-August": [6, 7, 8],
    "June-September": [6, 7, 8, 9],
    "June-October": [6, 7, 8, 9, 10],
    "May-October": [5, 6, 7, 8, 9, 10],
    "May-September": [5, 6, 7, 8, 9],
    "May-August": [5, 6, 7, 8],
    "July-August": [7, 8],
    "July-September": [7, 8, 9],
    "July-October": [7, 8, 9, 10],
    "August-October": [8, 9, 10],
    "September-November": [9, 10, 11],
    "May-November": [5, 6, 7, 8, 9, 10, 11],
}

# Explicit panel order for the two figures.
figure_1_combinations = [
    "May-November",
    "May-October",
    "May-September",
    "May-August",
    "June-October",
    "June-September",
]

figure_2_combinations = [
    "June-August",
    "July-October",
    "July-September",
    "July-August",
    "August-October",
    "September-November",
]


# ============================================================
# 5. CALCULATE ANNUAL MEAN TEMPERATURE AND ANOMALIES
# ============================================================

seasonal_temperature = pd.DataFrame(index=range(1985, 2027))
seasonal_temperature.index.name = "Year"

for combination_name, months in month_combinations.items():

    selected = climate[climate["Month"].isin(months)]

    seasonal_mean = selected.groupby("Year")["Temperature"].agg(
        ["mean", "count"]
    )

    # Require all selected months to be available.
    seasonal_mean.loc[
        seasonal_mean["count"] != len(months), "mean"
    ] = np.nan

    seasonal_temperature[combination_name] = seasonal_mean["mean"]

    # Temperature anomaly relative to the 1991-2020 baseline.
    baseline_mean = seasonal_temperature.loc[
        BASELINE_START:BASELINE_END, combination_name
    ].mean()

    seasonal_temperature[
        f"{combination_name}_Anomaly"
    ] = seasonal_temperature[combination_name] - baseline_mean

    print(
        f"{combination_name}: baseline mean = "
        f"{baseline_mean:.3f} °C"
    )

seasonal_temperature.to_csv(
    OUTPUT_DIR / "Seasonal_Temperature_and_Anomalies.csv"
)


# ============================================================
# 6. MATCH AAR WITH SEASONAL TEMPERATURE
# ============================================================

merged = aar.merge(
    seasonal_temperature,
    left_on="Year",
    right_index=True,
    how="left"
).sort_values("Year")

merged.to_csv(
    OUTPUT_DIR / "AAR_Seasonal_Temperature_Matched.csv",
    index=False
)

print("\n===== MATCHED DATA =====")
print(merged.head())


# ============================================================
# 7. REGRESSION AND MULTI-PANEL PLOTTING
# ============================================================

def calculate_regression(data, combination_name):
    """Calculate the AAR-temperature regression for one combination."""

    anomaly_column = f"{combination_name}_Anomaly"
    valid = data[["AAR", anomaly_column]].dropna()

    if len(valid) < 3:
        print(
            f"Skipping {combination_name}: "
            "fewer than 3 valid observations."
        )
        return None

    x = valid[anomaly_column]
    y = valid["AAR"]

    result = linregress(x, y)

    regression = {
        "Combination": combination_name,
        "Temperature_Anomaly": anomaly_column,
        "N": len(valid),
        "Slope": result.slope,
        "Intercept": result.intercept,
        "R_squared": result.rvalue ** 2,
        "p_value": result.pvalue,
        "Slope_SE": result.stderr,
        "x": x,
        "y": y,
    }

    print("\n===================================")
    print(f"Regression: AAR vs {combination_name}")
    print("===================================")
    print(f"N: {len(valid)}")
    print(f"Slope: {result.slope:.6f}")
    print(f"Intercept: {result.intercept:.6f}")
    print(f"R²: {result.rvalue ** 2:.4f}")
    print(f"P-value: {result.pvalue:.6f}")
    print(f"Standard error of slope: {result.stderr:.6f}")

    return regression


def plot_six_panel_figure(
    data,
    combinations,
    figure_title,
    output_name,
    point_colors
):
    """
    Plot six regressions in a 2-column x 3-row layout.

    The large figure dimensions and font sizes are intended to retain
    legibility when the figure is inserted into an A4 Word document.
    """

    fig, axes = plt.subplots(
        nrows=3,
        ncols=2,
        figsize=(12.8, 18.0)
    )

    axes = axes.flatten()
    figure_results = []

    for i, (combination_name, color) in enumerate(
        zip(combinations, point_colors)
    ):
        ax = axes[i]
        regression = calculate_regression(data, combination_name)

        if regression is None:
            ax.set_visible(False)
            continue

        figure_results.append({
            key: value
            for key, value in regression.items()
            if key not in ["x", "y"]
        })

        x = regression["x"]
        y = regression["y"]

        # Scatter points.
        ax.scatter(
            x,
            y,
            s=58,
            alpha=0.85,
            color=color,
            edgecolors="none",
            zorder=3
        )

        # Linear regression line.
        x_fit = np.linspace(x.min(), x.max(), 100)
        y_fit = regression["Slope"] * x_fit + regression["Intercept"]

        ax.plot(
            x_fit,
            y_fit,
            color="black",
            linewidth=2.2,
            zorder=2
        )

        # Concise panel title.
        panel_title = combination_name.replace("AAR vs ", "").replace("AAR vs", "").strip()
        ax.set_title(
            panel_title.replace("-", "–"),
            fontsize=22,
            fontweight="bold",
            pad=10
        )

        ax.set_xlabel(
            "Temperature anomaly (°C)",
            fontsize=18,
            labelpad=7
        )
        ax.set_ylabel(
            "AAR",
            fontsize=18,
            labelpad=7
        )

        ax.tick_params(
            axis="both",
            labelsize=16,
            width=1.1,
            length=4
        )

        # Regression statistics inside the panel.
        stats_text = (
            # f"N = {regression['N']}\n"
            f"p = {regression['p_value']:.3g}\n"
            f"R² = {regression['R_squared']:.2f}"
        )

        ax.text(
            0.97,
            0.97,
            stats_text,
            transform=ax.transAxes,
            fontsize=17,
            verticalalignment="top",
            horizontalalignment="right",
            linespacing=1.35,
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor="white",
                edgecolor="0.75",
                alpha=0.9
            )
        )

        # Slightly stronger axes; avoid overly fine lines.
        for spine in ax.spines.values():
            spine.set_linewidth(1.1)

        ax.grid(
            True,
            linewidth=0.7,
            alpha=0.25,
            zorder=1
        )

    fig.suptitle(
        figure_title,
        fontsize=25,
        fontweight="bold",
        y=0.995
    )

    # Keep enough space between panels for axis labels and titles.
    fig.tight_layout(
        rect=[0.02, 0.02, 0.98, 0.975],
        h_pad=2.8,
        w_pad=2.2
    )

    # Export at high resolution for Word.
    fig.savefig(
        OUTPUT_DIR / f"{output_name}.png",
        dpi=400,
        bbox_inches="tight",
        facecolor="white"
    )

    # Also save a vector version for crisp scaling in Word.
    fig.savefig(
        OUTPUT_DIR / f"{output_name}.pdf",
        bbox_inches="tight",
        facecolor="white"
    )

    plt.show()
    plt.close(fig)

    return figure_results


# ============================================================
# 8. GENERATE THE TWO 6-PANEL FIGURES
# ============================================================

# Distinct but restrained colours for the scatter points.
figure_1_colors = [
    "darkorange",
    "crimson",
    "royalblue",
    "teal",
    "purple",
    "forestgreen",
]

figure_2_colors = [
    "slateblue",
    "sienna",
    "deeppink",
    "olive",
    "darkcyan",
    "firebrick",
]

regression_results = []

regression_results.extend(
    plot_six_panel_figure(
        data=merged,
        combinations=figure_1_combinations,
        figure_title="AAR vs Temperature Anomalies",
        output_name="AAR_Temperature_Regression_Figure_1",
        point_colors=figure_1_colors
    )
)

regression_results.extend(
    plot_six_panel_figure(
        data=merged,
        combinations=figure_2_combinations,
        figure_title="AAR vs Temperature Anomalies",
        output_name="AAR_Temperature_Regression_Figure_2",
        point_colors=figure_2_colors
    )
)


# ============================================================
# 9. EXPORT REGRESSION RESULTS
# ============================================================

regression_results = pd.DataFrame(regression_results)

regression_results.to_csv(
    OUTPUT_DIR / "Regression_results_month_combinations.csv",
    index=False
)

print("\n===== FINAL REGRESSION RESULTS =====")
print(regression_results)

print("\nAnalysis complete!")
print(f"All outputs saved to: {OUTPUT_DIR}")
