# ============================================================
# Oregon Glaciers: Regional NOAA Climate–AAR Regressions
# Five glaciers pooled together; glacier-specific colours.
#
# Climate datasets (NOAA regional data):
#   1. May-October mean temperature (°F)
#   2. November-October mean temperature (°F)
#   3. October-September mean temperature (°F)
#   4. November-April precipitation (inches)
#
# Temperature:
#   Convert °F to °C, then calculate anomalies relative to 1991-2020.
#
# Precipitation:
#   Convert inches to mm. Regression uses total seasonal precipitation.
#
# For each climate variable:
#   - all available glacier-year AAR observations are plotted
#   - each glacier is a different colour
#   - one pooled linear regression is fitted to all points
#   - N, R², p-value, slope, and intercept are reported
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

AAR_FILE = BASE_DIR / "all_AAR.csv"

NOAA_FILES = {
    "May_Oct_Temperature": (
        "May_October_6month_temp_ave_1895_2026(F).txt",
        "temperature",
        "May-October average temperature"
    ),
    "Nov_Oct_Temperature": (
        "northern_cascades_Nov_Oct_12month_temp_1895_2026(F).txt",
        "temperature",
        "November-October average temperature"
    ),
    "Oct_Sep_Temperature": (
        "Oct_Sep_12month_temp(F)_1895_2026.txt",
        "temperature",
        "WYA average temperature"
    ),
    "Nov_Apr_Precipitation": (
        "Nov_April_precipitation(in)_1895_2026.txt",
        "precipitation",
        "November-April precipitation"
    ),
}

OUTPUT_DIR = BASE_DIR / "output_4_panel_NOAA_regional_regression"
OUTPUT_DIR.mkdir(exist_ok=True)

BASELINE_START = 1991
BASELINE_END = 2020

# ============================================================
# 2. READ AAR DATA
# ============================================================

aar_wide = pd.read_csv(AAR_FILE)
aar_wide.columns = aar_wide.columns.str.strip()

if "YEAR" not in aar_wide.columns:
    raise ValueError("AAR file must contain a 'YEAR' column.")

aar_wide["YEAR"] = pd.to_numeric(aar_wide["YEAR"], errors="coerce")

glacier_columns = [c for c in aar_wide.columns if c != "YEAR"]

for col in glacier_columns:
    aar_wide[col] = pd.to_numeric(aar_wide[col], errors="coerce")

aar_long = aar_wide.melt(
    id_vars="YEAR",
    value_vars=glacier_columns,
    var_name="Glacier",
    value_name="AAR"
)

aar_long = aar_long.dropna(subset=["YEAR", "AAR"]).copy()
aar_long["Year"] = aar_long["YEAR"].astype(int)

# Make glacier labels more readable
aar_long["Glacier"] = (
    aar_long["Glacier"]
    .str.replace("_AAR_interp", "", regex=False)
    .str.replace("_AAR", "", regex=False)
)

aar_long = aar_long[["Year", "Glacier", "AAR"]].sort_values(
    ["Year", "Glacier"]
)

print("\\n===== AAR DATA =====")
print(aar_long.head())
print("Glaciers:", aar_long["Glacier"].unique())
print("Total AAR observations:", len(aar_long))

# ============================================================
# 3. NOAA DATA READING FUNCTION
# ============================================================

def read_noaa_file(file_path, climate_type, climate_name):
    """
    Read NOAA text files with metadata lines beginning with '#'
    and data columns Date,Value.

    NOAA Date format is YYYYMM (e.g., 189510).
    The YYYY component is treated as the ending/label year of
    the climate period.
    """

    if not file_path.exists():
        raise FileNotFoundError(
            f"Could not find NOAA file:\\n{file_path}\\n"
            "Check the filename and make sure it is in the same folder "
            "as this Python script."
        )

    df = pd.read_csv(file_path, comment="#")
    df.columns = df.columns.str.strip()

    if not {"Date", "Value"}.issubset(df.columns):
        raise ValueError(
            f"{file_path.name} must contain columns named Date and Value."
        )

    df["Date"] = pd.to_numeric(df["Date"], errors="coerce")
    df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
    df = df.dropna(subset=["Date", "Value"]).copy()

    # Date is YYYYMM; use YYYY as the climate period label/year.
    df["Year"] = df["Date"].astype(int) // 100

    df = df[["Year", "Value"]].drop_duplicates("Year").sort_values("Year")

    if climate_type == "temperature":
        # NOAA temperature files are in Fahrenheit.
        df["Climate_C"] = (df["Value"] - 32) / 1.8

        baseline_mean = df.loc[
            df["Year"].between(BASELINE_START, BASELINE_END),
            "Climate_C"
        ].mean()

        df["Climate_Anomaly_C"] = df["Climate_C"] - baseline_mean

        df = df.rename(columns={
            "Value": "Climate_F",
            "Climate_C": "Climate_C"
        })

        predictor = "Climate_Anomaly_C"
        x_label = "Temperature anomaly (°C)"
        units_description = "Temperature anomaly (°C)"

        print(f"\\n{climate_name}")
        print(f"1991-2020 baseline mean: {baseline_mean:.3f} °C")

    elif climate_type == "precipitation":
        # NOAA precipitation file is in inches.
        df["Climate_mm"] = df["Value"] * 25.4

        predictor = "Climate_mm"
        x_label = "Precipitation (mm)"
        units_description = "Precipitation (mm)"

        df = df.rename(columns={"Value": "Climate_inches"})

    else:
        raise ValueError("Unknown climate_type.")

    df["Climate_Name"] = climate_name

    return df, predictor, x_label, units_description

# ============================================================
# 4. REGRESSION AND PLOT FUNCTION
# ============================================================

def run_pooled_regression(
    matched,
    predictor,
    x_label,
    climate_key,
    climate_name,
    output_prefix
):
    valid = matched[["Year", "Glacier", "AAR", predictor]].dropna().copy()

    if len(valid) < 3:
        print(f"Skipping {climate_key}: fewer than 3 matched observations.")
        return None

    x = valid[predictor]
    y = valid["AAR"]

    result = linregress(x, y)

    slope = result.slope
    intercept = result.intercept
    r_squared = result.rvalue ** 2
    p_value = result.pvalue
    slope_stderr = result.stderr

    print("\\n" + "=" * 60)
    print(f"POOLED REGRESSION: AAR vs {climate_name}")
    print("=" * 60)
    print(f"N (glacier-year observations): {len(valid)}")
    print(f"Number of glaciers: {valid['Glacier'].nunique()}")
    print(f"Number of years: {valid['Year'].nunique()}")
    print(f"Slope: {slope:.6f}")
    print(f"Intercept: {intercept:.6f}")
    print(f"R²: {r_squared:.4f}")
    print(f"P-value: {p_value:.6g}")
    print(f"Standard error of slope: {slope_stderr:.6f}")

    # Store data and statistics for the combined four-panel figure.
    plot_data[climate_key] = {
        "data": valid.copy(),
        "predictor": predictor,
        "x_label": x_label,
        "climate_name": climate_name,
        "slope": slope,
        "intercept": intercept,
        "r_squared": r_squared,
        "p_value": p_value,
        "n": len(valid),
    }

    # Export matched data for this climate variable
    matched_file = OUTPUT_DIR / f"{output_prefix}_matched_data.csv"
    valid.to_csv(matched_file, index=False)

    return {
        "Climate_Variable": climate_name,
        "Climate_Key": climate_key,
        "N_Glacier_Year_Observations": len(valid),
        "N_Glaciers": valid["Glacier"].nunique(),
        "N_Years": valid["Year"].nunique(),
        "Slope": slope,
        "Intercept": intercept,
        "R_squared": r_squared,
        "p_value": p_value,
        "Slope_SE": slope_stderr,
        "First_Year": valid["Year"].min(),
        "Last_Year": valid["Year"].max(),
        "Matched_Data": matched_file.name
    }

# ============================================================
# 5. PROCESS ALL NOAA CLIMATE FILES AND RUN REGRESSIONS
# ============================================================

regression_results = []
climate_summaries = []
plot_data = {}

for climate_key, file_info in NOAA_FILES.items():

    filename, climate_type, climate_name = file_info
    climate_file = BASE_DIR / filename

    climate_df, predictor, x_label, units_description = read_noaa_file(
        climate_file,
        climate_type,
        climate_name
    )

    # Export processed climate series
    climate_summary_file = OUTPUT_DIR / f"{climate_key}_climate_summary.csv"
    climate_df.to_csv(climate_summary_file, index=False)

    climate_summaries.append(climate_df)

    # Match climate to every glacier-year AAR observation
    matched = aar_long.merge(
        climate_df,
        on="Year",
        how="inner"
    )

    matched = matched.dropna(subset=["AAR", predictor]).copy()
    matched = matched.sort_values(["Year", "Glacier"])

    # Run pooled regression and generate scatter plot
    result = run_pooled_regression(
        matched=matched,
        predictor=predictor,
        x_label=x_label,
        climate_key=climate_key,
        climate_name=climate_name,
        output_prefix=climate_key
    )

    if result is not None:
        regression_results.append(result)

# ============================================================
# 6. FOUR-PANEL REGRESSION FIGURE
# ============================================================

panel_order = [
    "May_Oct_Temperature",
    "Nov_Oct_Temperature",
    "Oct_Sep_Temperature",
    "Nov_Apr_Precipitation",
]

# Five equally spaced colours from the viridis colour ramp.
glaciers = sorted(aar_long["Glacier"].dropna().unique())
viridis = plt.get_cmap("viridis")
colour_positions = np.linspace(0.08, 0.92, len(glaciers))
glacier_colours = {
    glacier: viridis(position)
    for glacier, position in zip(glaciers, colour_positions)
}

# Distinct marker shapes for the five glacier sites.
marker_shapes = ["o", "^", "s", "D", "P"]
glacier_markers = {
    glacier: marker_shapes[i % len(marker_shapes)]
    for i, glacier in enumerate(glaciers)
}

fig, axes = plt.subplots(2, 2, figsize=(12.8, 12))
axes = axes.flatten()

for ax, climate_key in zip(axes, panel_order):
    if climate_key not in plot_data:
        ax.set_visible(False)
        continue

    info = plot_data[climate_key]
    valid = info["data"]
    predictor = info["predictor"]

    for glacier in glaciers:
        glacier_data = valid[valid["Glacier"] == glacier]
        if glacier_data.empty:
            continue

        ax.scatter(
            glacier_data[predictor],
            glacier_data["AAR"],
            s=52,
            alpha=0.75,
            color=glacier_colours[glacier],
            marker=glacier_markers[glacier],
            edgecolors="white",
            linewidths=0.35,
            label=glacier,
            zorder=3
        )

    x = valid[predictor]
    x_fit = np.linspace(x.min(), x.max(), 100)
    y_fit = info["slope"] * x_fit + info["intercept"]

    ax.plot(
        x_fit, y_fit,
        color="black",
        linewidth=2.5,
        label="Pooled linear regression",
        zorder=2
    )

    stats_text = (
        f"N = {info['n']}\n"
        f"p = {info['p_value']:.3g}\n"
        f"R² = {info['r_squared']:.3f}"
    )
    ax.text(
        0.03, 0.97,
        stats_text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=12,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.88, edgecolor="0.5")
    )

    ax.set_title(info["climate_name"], fontsize=16, fontweight="bold", pad=10)
    ax.set_xlabel(info["x_label"], fontsize=13, fontweight="bold", labelpad=7)
    ax.set_ylabel("AAR", fontsize=13, fontweight="bold", labelpad=7)
    ax.tick_params(axis="both", labelsize=11, width=1.0, length=4)
    ax.grid(alpha=0.25)

# Shared legend across the four panels.
legend_handles, legend_labels = axes[0].get_legend_handles_labels()
fig.legend(
    legend_handles,
    legend_labels,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.005),
    ncol=3,
    frameon=True,
    fontsize=12,
    columnspacing=1.5,
    handlelength=2.0
)

fig.suptitle(
    "Regional Glacier AAR–Climate Relationships",
    fontsize=22,
    fontweight="bold",
    y=0.99
)

fig.tight_layout(
    rect=[0.025, 0.09, 0.975, 0.94],
    h_pad=2.6,
    w_pad=2.0
)

fig.savefig(
    OUTPUT_DIR / "NOAA_Regional_AAR_Regression_Four_Panel.png",
    dpi=400,
    bbox_inches="tight",
    facecolor="white"
)
fig.savefig(
    OUTPUT_DIR / "NOAA_Regional_AAR_Regression_Four_Panel.pdf",
    bbox_inches="tight",
    facecolor="white"
)
plt.show()
plt.close(fig)

# ============================================================
# 7. EXPORT SUMMARY RESULTS
# ============================================================

results_df = pd.DataFrame(regression_results)

results_file = OUTPUT_DIR / "NOAA_regional_regression_results.csv"
results_df.to_csv(results_file, index=False)

print("\\n===== SUMMARY OF ALL REGRESSIONS =====")
print(results_df.to_string(index=False))

# Export number of glacier observations available in each year
coverage = (
    aar_long.groupby("Year")["Glacier"]
    .nunique()
    .rename("Number_of_Glaciers_with_AAR")
    .reset_index()
)

coverage.to_csv(
    OUTPUT_DIR / "Annual_glacier_AAR_coverage.csv",
    index=False
)

print("\\nAnalysis complete!")
print(f"All output files saved in:\\n{OUTPUT_DIR}")

# ============================================================
# STATISTICAL NOTE
# ============================================================
# These are pooled ordinary least-squares regressions.
# Multiple glaciers in a given year share the same regional climate
# predictor, so glacier-year observations are not fully independent.
# These pooled plots/regressions are useful for visualising the
# regional relationship. For formal inference, consider a mixed-effects
# model or a year-clustered approach as a follow-up.
