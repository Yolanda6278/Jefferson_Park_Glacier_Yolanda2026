import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind
from pathlib import Path


# ============================================================
# REGIONAL AAR THRESHOLD ANALYSIS
# Regional glacier comparison (Collier, Eliot, Hayden, Jefferson, Reid)
#
# Climate predictor:
#   NOAA regional Water-Year temperature anomaly
#   Water Year = October-September, labelled by ending year
#
# Baseline:
#   1991-2020 NOAA mean Water-Year temperature
#
# AAR states:
#   Low AAR  < 0.3
#   High AAR >= 0.3
#
# Outliers are identified using the 1.5 x IQR rule and displayed
# as hollow circles. They remain included in all calculations.
# ============================================================


# ============================================================
# 1. FILE PATHS AND SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

AAR_FILE = BASE_DIR / "all_AAR.csv"

# NOAA regional rectangle: October-September, 12-month temperature
NOAA_FILE = BASE_DIR / "Oct_Sep_12month_temp(F)_1895_2026.txt"

OUTPUT_DIR = BASE_DIR / "Regional_AAR_NOAA_Threshold_2States"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BASELINE_START = 1991
BASELINE_END = 2020

AAR_THRESHOLD = 0.3

GLACIER_COLUMNS = {
    "Hayden_AAR_interp": "Hayden",
    "Collier_AAR_interp": "Collier",
    "Eliot_AAR_interp": "Eliot",
    "Reid_AAR_interp": "Reid",
    "Jefferson_AAR_interp": "Jefferson",
}

STATE_ORDER = [
    "Low AAR (<0.3)",
    "High AAR (>=0.3)",
]

STATE_LABELS = [
    "Low AAR\n(<0.3)",
    "High AAR\n(≥0.3)",
]

STATE_COLORS = ["#4C78A8", "#E07B39"]


# ============================================================
# 2. READ REGIONAL AAR DATA
# ============================================================

aar_raw = pd.read_csv(AAR_FILE)
aar_raw.columns = aar_raw.columns.str.strip()

required_aar_columns = ["YEAR"] + list(GLACIER_COLUMNS.keys())
missing_columns = [
    col for col in required_aar_columns
    if col not in aar_raw.columns
]

if missing_columns:
    raise ValueError(
        "Missing expected columns in all_AAR.csv: "
        f"{missing_columns}\n"
        f"Available columns: {aar_raw.columns.tolist()}"
    )

aar_raw = aar_raw[required_aar_columns].copy()
aar_raw = aar_raw.rename(
    columns={"YEAR": "Year", **GLACIER_COLUMNS}
)

aar_raw["Year"] = pd.to_numeric(aar_raw["Year"], errors="coerce")
aar_raw = aar_raw.dropna(subset=["Year"]).copy()
aar_raw["Year"] = aar_raw["Year"].astype(int)

for glacier in GLACIER_COLUMNS.values():
    aar_raw[glacier] = pd.to_numeric(
        aar_raw[glacier],
        errors="coerce"
    )

# Convert the five glacier columns into long format:
# one row per glacier per year.
aar_data = aar_raw.melt(
    id_vars="Year",
    var_name="Glacier",
    value_name="AAR"
)

aar_data = aar_data.dropna(subset=["AAR"]).copy()
aar_data = aar_data.sort_values(
    ["Year", "Glacier"]
).reset_index(drop=True)

print("\n" + "=" * 65)
print("REGIONAL AAR DATA")
print("=" * 65)

print(
    aar_data.groupby("Glacier").agg(
        N=("AAR", "count"),
        First_Year=("Year", "min"),
        Last_Year=("Year", "max"),
    )
)

print(f"\nTotal glacier-year AAR observations: {len(aar_data)}")


# ============================================================
# 3. READ NOAA REGIONAL WATER-YEAR TEMPERATURE DATA
# ============================================================

def read_noaa_water_year(filepath):
    """
    Read the NOAA regional October-September 12-month temperature file.

    Expected NOAA structure:
        First three rows: metadata
        Following rows: Date, Value
        Date: annual date code beginning with the 4-digit year
        Value: Water-Year temperature in degrees Fahrenheit

    The year in the NOAA date field is treated as the ending year
    of the October-September Water Year.
    """

    if not filepath.exists():
        raise FileNotFoundError(
            f"NOAA file not found:\n{filepath}\n"
            "Check that the filename and folder location are correct."
        )

    noaa = pd.read_csv(
        filepath,
        skiprows=3,
        header=None,
        sep=",",
        usecols=[0, 1],
        dtype=str
    )

    noaa.columns = ["Date", "Temperature_F"]

    noaa["Date"] = noaa["Date"].astype(str).str.strip()
    noaa["Temperature_F"] = pd.to_numeric(
        noaa["Temperature_F"],
        errors="coerce"
    )

    # Extract the first four digits as the year.
    # This supports NOAA date codes such as YYYY or YYYYMM.
    noaa["Year"] = pd.to_numeric(
        noaa["Date"].str.extract(r"(\d{4})", expand=False),
        errors="coerce"
    )

    noaa = noaa.dropna(
        subset=["Year", "Temperature_F"]
    ).copy()

    noaa["Year"] = noaa["Year"].astype(int)

    # Convert Fahrenheit to Celsius.
    noaa["WYA"] = (
        noaa["Temperature_F"] - 32.0
    ) / 1.8

    noaa = noaa[["Year", "WYA", "Temperature_F"]]
    noaa = noaa.sort_values("Year").reset_index(drop=True)

    # The NOAA file should contain one annual Water-Year value per year.
    duplicated_years = noaa.loc[
        noaa["Year"].duplicated(keep=False),
        "Year"
    ].unique()

    if len(duplicated_years) > 0:
        raise ValueError(
            "More than one NOAA record was found for some years: "
            f"{duplicated_years.tolist()}. "
            "Check whether the selected NOAA file is already an annual "
            "October-September series."
        )

    if noaa.empty:
        raise ValueError(
            "No valid annual NOAA records were read. "
            "Check the NOAA file format and skiprows setting."
        )

    return noaa


noaa_data = read_noaa_water_year(NOAA_FILE)

print("\n" + "=" * 65)
print("NOAA REGIONAL WATER-YEAR TEMPERATURE")
print("=" * 65)

print(
    f"NOAA data coverage: "
    f"{noaa_data['Year'].min()}-{noaa_data['Year'].max()}"
)
print(noaa_data.head())


# ============================================================
# 4. CALCULATE 1991-2020 NOAA WATER-YEAR BASELINE
# ============================================================

baseline_data = noaa_data.loc[
    noaa_data["Year"].between(BASELINE_START, BASELINE_END),
    "WYA"
].dropna()

if len(baseline_data) == 0:
    raise ValueError(
        f"No valid NOAA Water-Year data found for "
        f"{BASELINE_START}-{BASELINE_END}."
    )

if len(baseline_data) < (BASELINE_END - BASELINE_START + 1):
    print(
        "\nWARNING: The NOAA baseline contains "
        f"{len(baseline_data)} valid years, rather than 30."
    )

noaa_baseline = baseline_data.mean()

noaa_data["WYA_Anomaly"] = (
    noaa_data["WYA"] - noaa_baseline
)

print("\n" + "=" * 65)
print("NOAA WATER-YEAR TEMPERATURE BASELINE")
print("=" * 65)

print(
    f"{BASELINE_START}-{BASELINE_END} NOAA WYA baseline: "
    f"{noaa_baseline:.3f} °C"
)


# ============================================================
# 5. MERGE REGIONAL AAR AND NOAA CLIMATE DATA
# ============================================================

merged = aar_data.merge(
    noaa_data[["Year", "WYA", "WYA_Anomaly"]],
    on="Year",
    how="inner",
    validate="many_to_one"
)

merged = merged.sort_values(
    ["Year", "Glacier"]
).reset_index(drop=True)

if merged.empty:
    raise ValueError(
        "No overlapping years were found between all_AAR.csv "
        "and the NOAA Water-Year dataset."
    )

# Classify each glacier-year observation by its AAR.
merged["AAR_State"] = np.where(
    merged["AAR"] < AAR_THRESHOLD,
    "Low AAR (<0.3)",
    "High AAR (>=0.3)"
)

merged["AAR_State"] = pd.Categorical(
    merged["AAR_State"],
    categories=STATE_ORDER,
    ordered=True
)

print("\n" + "=" * 65)
print("MERGED REGIONAL DATA")
print("=" * 65)

print(f"Matched glacier-year observations: {len(merged)}")
print(
    f"Matched year range: "
    f"{merged['Year'].min()}-{merged['Year'].max()}"
)

print("\nObservations by glacier:")
print(
    merged.groupby("Glacier", observed=False)
    .agg(
        N=("AAR", "count"),
        First_Year=("Year", "min"),
        Last_Year=("Year", "max"),
    )
)

print("\nAAR state counts:")
print(
    merged["AAR_State"].value_counts(sort=False)
)


# ============================================================
# 6. CALCULATE STATISTICS BY AAR STATE
# ============================================================

def calculate_statistics(data, variable, variable_name):
    results = []

    for state in STATE_ORDER:
        values = data.loc[
            data["AAR_State"] == state,
            variable
        ].dropna()

        results.append({
            "AAR_State": state,
            "Variable": variable_name,
            "n": len(values),
            "Mean": values.mean(),
            "SD": values.std(),
            "Mean_plus_SD": values.mean() + values.std(),
            "Mean_minus_SD": values.mean() - values.std(),
            "Minimum": values.min(),
            "Maximum": values.max(),
        })

    return pd.DataFrame(results)


wya_statistics = calculate_statistics(
    merged,
    "WYA",
    "NOAA Water-Year Average Temperature"
)

anomaly_statistics = calculate_statistics(
    merged,
    "WYA_Anomaly",
    "NOAA Water-Year Temperature Anomaly"
)

statistics = pd.concat(
    [wya_statistics, anomaly_statistics],
    ignore_index=True
)

print("\n" + "=" * 65)
print("REGIONAL TEMPERATURE STATISTICS BY AAR STATE")
print("=" * 65)

print(statistics.to_string(index=False))


# ============================================================
# 7. WELCH'S T-TEST
# ============================================================

def perform_welch_test(data, variable):
    low = data.loc[
        data["AAR_State"] == STATE_ORDER[0],
        variable
    ].dropna()

    high = data.loc[
        data["AAR_State"] == STATE_ORDER[1],
        variable
    ].dropna()

    if len(low) < 2 or len(high) < 2:
        t_stat, p_value = np.nan, np.nan
    else:
        t_stat, p_value = ttest_ind(
            low,
            high,
            equal_var=False,
            nan_policy="omit"
        )

    return pd.DataFrame([{
        "Variable": variable,
        "Comparison": "Low AAR vs High AAR",
        "Low_AAR_n": len(low),
        "High_AAR_n": len(high),
        "t_statistic": t_stat,
        "p_value": p_value,
    }])


wya_test = perform_welch_test(merged, "WYA")
anomaly_test = perform_welch_test(merged, "WYA_Anomaly")

test_results = pd.concat(
    [wya_test, anomaly_test],
    ignore_index=True
)

print("\n" + "=" * 65)
print("WELCH'S T-TEST RESULTS")
print("=" * 65)

print(test_results.to_string(index=False))


def format_p_value(p):
    if pd.isna(p):
        return "p = NA"
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.3f}"


# ============================================================
# 8. CREATE TEMPERATURE ANOMALY THRESHOLD TABLE
# ============================================================

threshold_columns = [
    "AAR < 0.3",
    "AAR >= 0.3"
]

threshold_stats = []

for state in STATE_ORDER:
    values = merged.loc[
        merged["AAR_State"] == state,
        "WYA_Anomaly"
    ].dropna()

    mean = values.mean()
    sd = values.std()

    threshold_stats.append([
        mean,
        sd,
        mean + sd,
        mean - sd
    ])

threshold_table = pd.DataFrame(
    {
        threshold_columns[0]: threshold_stats[0],
        threshold_columns[1]: threshold_stats[1],
    },
    index=[
        "Mean (x̄)",
        "Standard deviation (σ)",
        "x̄ + σ",
        "x̄ − σ",
    ]
)

print("\n" + "=" * 65)
print("REGIONAL NOAA WATER-YEAR TEMPERATURE ANOMALY THRESHOLDS")
print(f"Baseline: {BASELINE_START}-{BASELINE_END}")
print("=" * 65)

print(threshold_table)


# Save threshold table as an image.
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.axis("off")

cell_text = [
    [
        f"{value:.6f}" if pd.notna(value) else "NA"
        for value in row
    ]
    for row in threshold_table.values
]

table = ax.table(
    cellText=cell_text,
    rowLabels=threshold_table.index,
    colLabels=threshold_table.columns,
    cellLoc="center",
    rowLoc="center",
    loc="center"
)

table.auto_set_font_size(False)
table.set_fontsize(13)
table.scale(1.15, 1.8)

for (row, col), cell in table.get_celld().items():
    cell.set_edgecolor("black")
    cell.set_linewidth(1.2)

    if row == 0:
        cell.set_text_props(weight="bold")
        cell.set_facecolor("#E6E6E6")
    elif col == -1:
        cell.set_text_props(weight="bold")
        cell.set_facecolor("#F2F2F2")

ax.set_title(
    "Regional NOAA Water-Year Temperature Anomaly Thresholds\n"
    f"({BASELINE_START}-{BASELINE_END} baseline)",
    fontsize=15,
    fontweight="bold",
    pad=20
)

plt.tight_layout()

threshold_table_png = OUTPUT_DIR / (
    "Regional_NOAA_WYA_Anomaly_Threshold_Table_2States.png"
)

plt.savefig(
    threshold_table_png,
    dpi=300,
    bbox_inches="tight"
)
plt.close(fig)

threshold_table_csv = OUTPUT_DIR / (
    "Regional_NOAA_WYA_Anomaly_Threshold_Table_2States.csv"
)
threshold_table.to_csv(threshold_table_csv)


# ============================================================
# 9. IDENTIFY OUTLIERS AND PLOT WYA ANOMALY
# ============================================================

print("\n" + "=" * 65)
print("OUTLIERS: REGIONAL NOAA WATER-YEAR TEMPERATURE ANOMALY")
print("=" * 65)

fig, ax = plt.subplots(figsize=(9, 6))

box_data = [
    merged.loc[
        merged["AAR_State"] == state,
        "WYA_Anomaly"
    ].dropna()
    for state in STATE_ORDER
]

# Hide Matplotlib's default outlier symbols because individual
# observations are drawn below as filled/hollow circles.
box = ax.boxplot(
    box_data,
    tick_labels=STATE_LABELS,
    patch_artist=True,
    widths=0.55,
    showmeans=True,
    showfliers=False,
    meanprops={
        "marker": "D",
        "markerfacecolor": "black",
        "markeredgecolor": "black",
        "markersize": 6
    }
)

for patch, color in zip(box["boxes"], STATE_COLORS):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)

np.random.seed(42)

for i, state in enumerate(STATE_ORDER, start=1):

    group_data = merged.loc[
        merged["AAR_State"] == state,
        ["Year", "Glacier", "WYA_Anomaly"]
    ].dropna().reset_index(drop=True)

    values = group_data["WYA_Anomaly"].to_numpy()

    if len(values) == 0:
        continue

    q1 = np.percentile(values, 25)
    q3 = np.percentile(values, 75)
    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    normal_mask = (
        (values >= lower_bound) &
        (values <= upper_bound)
    )
    outlier_mask = ~normal_mask

    print(f"\n{state}")
    print(f"Q1 = {q1:.3f} °C")
    print(f"Q3 = {q3:.3f} °C")
    print(f"IQR = {iqr:.3f} °C")
    print(f"Lower bound = {lower_bound:.3f} °C")
    print(f"Upper bound = {upper_bound:.3f} °C")
    print(f"Number of outliers = {outlier_mask.sum()}")

    if outlier_mask.any():
        outlier_report = group_data.loc[
            outlier_mask,
            ["Year", "Glacier", "WYA_Anomaly"]
        ].copy()

        print("\nOutlier observations:")
        print(outlier_report.to_string(index=False))

    jitter = np.random.normal(0, 0.04, len(values))
    x = np.full(len(values), i) + jitter

    # Normal observations: filled black circles.
    ax.scatter(
        x[normal_mask],
        values[normal_mask],
        color="black",
        alpha=0.6,
        s=35,
        zorder=3
    )

    # Outliers: hollow circles. They remain in the dataset
    # and are included in all statistics and the t-test.
    ax.scatter(
        x[outlier_mask],
        values[outlier_mask],
        facecolors="none",
        edgecolors="black",
        linewidths=1.0,
        s=45,
        zorder=5
    )

    # Label outlier years and glacier names.
    for x_pos, y_pos, year, glacier in zip(
        x[outlier_mask],
        values[outlier_mask],
        group_data.loc[outlier_mask, "Year"],
        group_data.loc[outlier_mask, "Glacier"]
    ):
        ax.annotate(
            f"{year} ({glacier})",
            (x_pos, y_pos),
            xytext=(0, -15),
            textcoords="offset points",
            fontsize=8,
            ha="center",
            va="top"
        )

# Zero-anomaly reference line.
ax.axhline(
    0,
    color="gray",
    linestyle="--",
    linewidth=1.5,
    alpha=0.8
)

ax.set_ylabel(
    "NOAA Water-Year Temperature Anomaly (°C)",
    fontsize=14,
    fontweight="bold"
)

ax.set_title(
    "Regional NOAA Water-Year Temperature Anomaly by AAR State\n"
    f"({BASELINE_START}-{BASELINE_END} baseline)",
    fontsize=15,
    fontweight="bold"
)

ax.grid(
    axis="y",
    linestyle="-",
    alpha=0.3
)

ax.tick_params(
    axis="both",
    labelsize=12
)

p_text = (
    "Welch's t-test\n"
    "Low AAR vs High AAR: "
    f"{format_p_value(anomaly_test.iloc[0]['p_value'])}"
)

ax.text(
    0.98,
    0.98,
    p_text,
    transform=ax.transAxes,
    fontsize=10,
    verticalalignment="top",
    horizontalalignment="right",
    bbox=dict(
        boxstyle="round",
        facecolor="white",
        alpha=0.85,
        edgecolor="gray"
    )
)

plt.tight_layout()

anomaly_plot_file = OUTPUT_DIR / (
    "Regional_NOAA_WYA_Anomaly_by_AAR_2States.png"
)

plt.savefig(
    anomaly_plot_file,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 10. EXPORT RESULTS
# ============================================================

merged_file = OUTPUT_DIR / (
    "Regional_AAR_NOAA_WYA_Anomaly_Merged_Data.csv"
)
statistics_file = OUTPUT_DIR / (
    "Regional_NOAA_WYA_Statistics_by_AAR_State.csv"
)
test_file = OUTPUT_DIR / (
    "Regional_NOAA_WYA_Welch_Ttest_Results.csv"
)
noaa_file = OUTPUT_DIR / (
    "NOAA_Regional_WYA_Temperature_and_Anomaly.csv"
)

merged.to_csv(merged_file, index=False)
statistics.to_csv(statistics_file, index=False)
test_results.to_csv(test_file, index=False)
noaa_data.to_csv(noaa_file, index=False)

print("\n" + "=" * 65)
print("REGIONAL THRESHOLD ANALYSIS COMPLETE")
print("=" * 65)

print("\nOutput files:")
print(f"1. Merged data: {merged_file}")
print(f"2. Statistics: {statistics_file}")
print(f"3. Welch's t-test: {test_file}")
print(f"4. Threshold table (PNG): {threshold_table_png}")
print(f"5. Threshold table (CSV): {threshold_table_csv}")
print(f"6. WYA anomaly plot: {anomaly_plot_file}")
print(f"7. NOAA WYA data: {noaa_file}")
