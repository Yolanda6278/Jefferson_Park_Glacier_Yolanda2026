import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# ============================================================
# 1. FILE PATHS AND SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

AAR_FILE = BASE_DIR / "AAR_interpolation_extrapolation_19Nov.csv"

SNOTEL_FILE = BASE_DIR / "snotel_hogg_pass_mud_ridge.csv"

SNOTEL_MAY_FILE = BASE_DIR / "snotel_hogg_pass_may1st.csv"

PRISM_FILE = BASE_DIR / "PRISM_ppt_tmin_tmean_tmax_Preliminary_800m_197901_202610_44.6841_-121.8070.csv"

OUTPUT_DIR = BASE_DIR / "AAR_Climate_States_Statistics_2States"
OUTPUT_DIR.mkdir(exist_ok=True)


# Baseline period
BASELINE_START = 1991
BASELINE_END = 2020


# ============================================================
# 2. READ AAR DATA
# ============================================================

aar_data = pd.read_csv(AAR_FILE)

aar_data = aar_data.rename(columns={
    "YEAR": "Year"
})

aar_data = aar_data[[
    "Year",
    "AAR"
]].copy()

aar_data["Year"] = pd.to_numeric(
    aar_data["Year"],
    errors="coerce"
)

aar_data["AAR"] = pd.to_numeric(
    aar_data["AAR"],
    errors="coerce"
)

aar_data = aar_data.dropna()


# ============================================================
# 3. READ SNOTEL APRIL SWE DATA
# ============================================================

snotel_data = pd.read_csv(SNOTEL_FILE)

snotel_data = snotel_data.rename(columns={
    snotel_data.columns[0]: "Year",
    snotel_data.columns[2]: "April_SWE_in"
})

snotel_data = snotel_data[[
    "Year",
    "April_SWE_in"
]].copy()

snotel_data["Year"] = pd.to_numeric(
    snotel_data["Year"],
    errors="coerce"
)

snotel_data["April_SWE_in"] = pd.to_numeric(
    snotel_data["April_SWE_in"],
    errors="coerce"
)

snotel_data = snotel_data.dropna()

# Sort by Year (ascending), regardless of original file order
snotel_data = snotel_data.sort_values("Year").drop_duplicates(
    subset="Year",
    keep="last"
)

# Convert inches to mm
snotel_data["April_SWE_mm"] = (
    snotel_data["April_SWE_in"] * 25.4
)


# ============================================================
# 3.5 READ SNOTEL MAY 1 SWE DATA
# ============================================================

snotel_may_data = pd.read_csv(SNOTEL_MAY_FILE)

# May file format: Date, SWE (in); data are in ascending order
snotel_may_data["Date"] = pd.to_datetime(
    snotel_may_data.iloc[:, 0],
    errors="coerce"
)

snotel_may_data["Year"] = snotel_may_data["Date"].dt.year

snotel_may_data["May_1_SWE_in"] = pd.to_numeric(
    snotel_may_data.iloc[:, 1],
    errors="coerce"
)

snotel_may_data = snotel_may_data[[
    "Year",
    "May_1_SWE_in"
]].dropna()

snotel_may_data["Year"] = snotel_may_data["Year"].astype(int)

# Convert inches to mm
snotel_may_data["May_1_SWE_mm"] = (
    snotel_may_data["May_1_SWE_in"] * 25.4
)

# Sort by Year (ascending), regardless of original file order
snotel_may_data = snotel_may_data.sort_values("Year").drop_duplicates(
    subset="Year",
    keep="last"
)

print("\nHogg Pass May 1st SWE data:")
print(snotel_may_data.head())


# ============================================================
# 4. READ PRISM DATA
# ============================================================

climate = pd.read_csv(
    PRISM_FILE,
    skiprows=10
)

# Clean column names
climate.columns = climate.columns.str.strip()

# Rename columns for easier processing
climate = climate.rename(columns={
    "Date": "Date",
    "ppt (mm)": "Precipitation",
    "tmin (degrees C)": "Tmin",
    "tmean (degrees C)": "Tmean",
    "tmax (degrees C)": "Tmax"
})

# Convert Date to datetime
climate["Date"] = pd.to_datetime(
    climate["Date"],
    format="%Y-%m",
    errors="coerce"
)

# Convert climate variables to numeric
for column in [
    "Precipitation",
    "Tmin",
    "Tmean",
    "Tmax"
]:
    climate[column] = pd.to_numeric(
        climate[column],
        errors="coerce"
    )

# Remove invalid rows
climate = climate.dropna(
    subset=["Date", "Tmean"]
)

# Extract year and month
climate["Year"] = climate["Date"].dt.year
climate["Month"] = climate["Date"].dt.month

print("\nPRISM data loaded successfully.")

print(climate.head())

print(f"\nDate range: {climate['Date'].min()} to {climate['Date'].max()}")


# ============================================================
# 5. CALCULATE WATER YEAR AVERAGE TEMPERATURE
# ============================================================

# Water year:
# October of previous calendar year
# through September of current calendar year

climate["Water_Year"] = climate["Year"]

climate.loc[
    climate["Month"] >= 10,
    "Water_Year"
] += 1


water_year_climate = climate.groupby(
    "Water_Year"
).agg(
    WYA=("Tmean", "mean"),
    Temperature_Months=("Tmean", "count")
)


# Require all 12 months
water_year_climate.loc[
    water_year_climate["Temperature_Months"] != 12,
    "WYA"
] = np.nan


water_year_climate.index.name = "Year"


# ============================================================
# 6. CALCULATE WATER YEAR TEMPERATURE ANOMALY
# ============================================================

baseline = water_year_climate.loc[
    BASELINE_START:BASELINE_END,
    "WYA"
].mean()


water_year_climate["WYA_Anomaly"] = (
    water_year_climate["WYA"] - baseline
)


print("\n" + "="*60)
print("WATER YEAR TEMPERATURE")
print("="*60)

print(f"1991-2020 WYA baseline = {baseline:.3f} °C")


# ============================================================
# 7. MERGE DATASETS
# ============================================================

merged = aar_data.merge(
    water_year_climate,
    left_on="Year",
    right_index=True,
    how="inner"
)

merged = merged.merge(
    snotel_data,
    on="Year",
    how="left"
)

merged = merged.merge(
    snotel_may_data,
    on="Year",
    how="left"
)

merged = merged.sort_values(
    "Year"
).reset_index(drop=True)


print("\n" + "="*60)
print("MERGED DATA")
print("="*60)

print(merged)

print(f"\nMatched years: {len(merged)}")


# ============================================================
# 8. CLASSIFY AAR STATES
# ============================================================

def classify_aar(aar):
    if aar < 0.3:
        return "Low AAR (<0.3)"
    else:
        return "High AAR (>=0.3)"

merged["AAR_State"] = merged["AAR"].apply(
    classify_aar
)


# Set category order
state_order = [
    "Low AAR (<0.3)",
    "High AAR (>=0.3)"
]

merged["AAR_State"] = pd.Categorical(
    merged["AAR_State"],
    categories=state_order,
    ordered=True
)


print("\nAAR state counts:")

print(
    merged["AAR_State"].value_counts(
        sort=False
    )
)

# ============================================================
# 8.5 STATISTICAL TESTS
# ============================================================

from scipy.stats import ttest_ind



def perform_pairwise_tests(data, variable):

    comparisons = [
        ("Low AAR (<0.3)", "High AAR (>=0.3)")
    ]

    results = []

    raw_p_values = []

    for group_1, group_2 in comparisons:

        data_1 = data.loc[
            data["AAR_State"] == group_1,
            variable
        ].dropna()

        data_2 = data.loc[
            data["AAR_State"] == group_2,
            variable
        ].dropna()


        # Welch's t-test
        t_stat, p_value = ttest_ind(
            data_1,
            data_2,
            equal_var=False
        )


        results.append({
            "Variable": variable,
            "Comparison": f"{group_1} vs {group_2}",
            "Group_1_n": len(data_1),
            "Group_2_n": len(data_2),
            "t_statistic": t_stat,
            "Raw_p_value": p_value
        })

        raw_p_values.append(p_value)


    # Only one pairwise comparison is performed, so no multiple-comparison
    # correction is required. The adjusted p-value equals the raw p-value.
    for i, p_value in enumerate(raw_p_values):
        results[i]["Adjusted_p_value"] = p_value


    return pd.DataFrame(results)


# ============================================================
# 8.6 P-VALUE FORMATTER
# ============================================================

def format_p_value(p):

    if p < 0.001:
        return "p < 0.001"

    else:
        return f"p = {p:.3f}"


# ============================================================
# 9. FUNCTION TO CALCULATE STATISTICS
# ============================================================

def calculate_statistics(data, variable, variable_name):

    results = []

    for state in state_order:

        group = data[
            data["AAR_State"] == state
        ][variable].dropna()

        n = len(group)

        mean = group.mean()

        sd = group.std()

        mean_plus_sd = mean + sd

        mean_minus_sd = mean - sd


        results.append({
            "AAR_State": state,
            "Variable": variable_name,
            "n": n,
            "Mean": mean,
            "SD": sd,
            "Mean_plus_SD": mean_plus_sd,
            "Mean_minus_SD": mean_minus_sd
        })


    return pd.DataFrame(results)


# ============================================================
# 10. CALCULATE WYA STATISTICS
# ============================================================

wya_stats = calculate_statistics(
    data=merged,
    variable="WYA",
    variable_name="Water Year Average Temperature"
)


wya_anomaly_stats = calculate_statistics(
    data=merged,
    variable="WYA_Anomaly",
    variable_name="Water Year Temperature Anomaly"
)


# ============================================================
# 11. CALCULATE APRIL SWE STATISTICS
# ============================================================

swe_stats = calculate_statistics(
    data=merged,
    variable="April_SWE_mm",
    variable_name="April SWE"
)

may_swe_stats = calculate_statistics(
    data=merged,
    variable="May_1_SWE_mm",
    variable_name="May 1st SWE"
)


# ============================================================
# 12. COMBINE STATISTICS
# ============================================================

statistics = pd.concat(
    [
        wya_stats,
        wya_anomaly_stats,
        swe_stats,
        may_swe_stats
    ],
    ignore_index=True
)


print("\n" + "="*60)
print("STATISTICAL SUMMARY")
print("="*60)

print(statistics)

# ============================================================
# 12.5 PAIRWISE P-VALUE ANALYSIS
# ============================================================

wya_tests = perform_pairwise_tests(
    merged,
    variable="WYA"
)

wya_anomaly_tests = perform_pairwise_tests(
    merged,
    variable="WYA_Anomaly"
)

swe_tests = perform_pairwise_tests(
    merged,
    variable="April_SWE_mm"
)

may_swe_tests = perform_pairwise_tests(
    merged,
    variable="May_1_SWE_mm"
)


pvalue_results = pd.concat(
    [
        wya_tests,
        wya_anomaly_tests,
        swe_tests,
        may_swe_tests
    ],
    ignore_index=True
)


print("\n" + "="*60)
print("PAIRWISE TEST RESULTS")
print("="*60)

print(pvalue_results)


# ============================================================
# 12.6 CREATE TEMPERATURE THRESHOLD TABLE FIGURE
# ============================================================

# Calculate WYA anomaly statistics for the two AAR states.
threshold_states = [
    "Low AAR (<0.3)",
    "High AAR (>=0.3)"
]

threshold_columns = [
    "AAR < 0.3",
    "AAR >= 0.3"
]

threshold_stats = []

for state in threshold_states:
    values = merged.loc[merged["AAR_State"] == state, "WYA_Anomaly"].dropna()
    mean = values.mean()
    sd = values.std()
    threshold_stats.append([mean, sd, mean + sd, mean - sd])

threshold_table_df = pd.DataFrame(
    {
        threshold_columns[0]: threshold_stats[0],
        threshold_columns[1]: threshold_stats[1]
    },
    index=["Mean (x̄)", "Standard deviation (σ)", "x̄ + σ", "x̄ − σ"]
)

print("\\nTemperature threshold table (WYA anomaly relative to 1991-2020):")
print(threshold_table_df)

# Create a publication-style table image
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.axis("off")

cell_text = [
    [f"{value:.6f}" if pd.notna(value) else "NA" for value in row]
    for row in threshold_table_df.values
]

table = ax.table(
    cellText=cell_text,
    rowLabels=threshold_table_df.index,
    colLabels=threshold_table_df.columns,
    cellLoc="center",
    rowLoc="center",
    loc="center"
)

table.auto_set_font_size(False)
table.set_fontsize(13)
table.scale(1.15, 1.8)

# Style table cells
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
    "Water Year Temperature Anomaly Thresholds by AAR State\n(1991–2020 baseline)",
    fontsize=16,
    fontweight="bold",
    pad=20
)

plt.tight_layout()

threshold_table_file = OUTPUT_DIR / "WYA_Anomaly_Temperature_Threshold_Table_2States.png"
plt.savefig(threshold_table_file, dpi=300, bbox_inches="tight")
plt.close(fig)

# Also export the numerical table
threshold_table_csv = OUTPUT_DIR / "WYA_Anomaly_Temperature_Threshold_Table_2States.csv"
threshold_table_df.to_csv(threshold_table_csv)

print(f"\\nTemperature anomaly threshold table image saved to:\\n{threshold_table_file}")
print(f"Temperature anomaly threshold table CSV saved to:\\n{threshold_table_csv}")

# ============================================================
# 13. EXPORT STATISTICS
# ============================================================

statistics_file = OUTPUT_DIR / "AAR_2State_Climate_Statistics.csv"

statistics.to_csv(
    statistics_file,
    index=False
)

print(f"\nStatistics saved to:")
print(statistics_file)

# Export p-value results

pvalue_file = OUTPUT_DIR / "2State_Ttest_Results.csv"

pvalue_results.to_csv(
    pvalue_file,
    index=False
)

print(f"\nP-value results saved to:")
print(pvalue_file)


# ============================================================
# 14. EXPORT MERGED DATA
# ============================================================

merged_file = OUTPUT_DIR / "Merged_AAR_2States_WYA_April_May_1st_SWE.csv"

merged.to_csv(
    merged_file,
    index=False
)

print(f"\nMerged data saved to:")
print(merged_file)


# ============================================================
# 15. PLOT WYA
# ============================================================

fig, ax = plt.subplots(
    figsize=(9, 6)
)


wya_box_data = [
    merged.loc[
        merged["AAR_State"] == state,
        "WYA"
    ].dropna()
    for state in state_order
]


wya_labels = [
    f"Low AAR\n(<0.3)",
    f"High AAR\n(≥0.3)"
]


box = ax.boxplot(
    wya_box_data,
    tick_labels=wya_labels,
    patch_artist=True,
    widths=0.55,
    showmeans=True,
    meanprops={
        "marker": "D",
        "markerfacecolor": "black",
        "markeredgecolor": "black",
        "markersize": 6
    }
)


colors = [
    "#4C78A8",
    "#E07B39"
]


for patch, color in zip(
    box["boxes"],
    colors
):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)


# Individual points
np.random.seed(42)

for i, group in enumerate(
    wya_box_data,
    start=1
):

    jitter = np.random.normal(
        0,
        0.04,
        size=len(group)
    )

    ax.scatter(
        np.full(len(group), i) + jitter,
        group,
        color="black",
        alpha=0.6,
        s=35,
        zorder=3
    )


ax.set_ylabel(
    "Water Year Average Temperature (°C)",
    fontsize=14,
    fontweight="bold"
)

ax.set_title(
    "Water Year Average Temperature by AAR State",
    fontsize=16,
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

# Pairwise p-values
p_text = (
    "Welch's t-test\n"
    f"Low AAR vs High AAR: "
    f"{format_p_value(wya_tests.iloc[0]['Adjusted_p_value'])}"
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


wya_plot_file = OUTPUT_DIR / "WYA_by_AAR_2States.png"

plt.savefig(
    wya_plot_file,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 15.5 PLOT WYA ANOMALY
# ============================================================

fig, ax = plt.subplots(
    figsize=(9, 6)
)


wya_anomaly_box_data = [
    merged.loc[
        merged["AAR_State"] == state,
        "WYA_Anomaly"
    ].dropna()
    for state in state_order
]

# ============================================================
# Identify and print boxplot outliers (1.5 × IQR rule)
# ============================================================

print("\n" + "="*60)
print("OUTLIERS: WATER YEAR TEMPERATURE ANOMALY")
print("="*60)

for state in state_order:

    group = merged.loc[
        merged["AAR_State"] == state,
        ["Year", "WYA_Anomaly"]
    ].dropna()

    values = group["WYA_Anomaly"]

    # Calculate Q1, Q3 and IQR
    Q1 = values.quantile(0.25)
    Q3 = values.quantile(0.75)
    IQR = Q3 - Q1

    # Calculate outlier boundaries
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    # Identify outliers
    outliers = group[
        (group["WYA_Anomaly"] < lower_bound) |
        (group["WYA_Anomaly"] > upper_bound)
    ].copy()

        # Print outlier years separately for Low AAR
    if state == "Low AAR (<0.3)":

        upper_outliers = group[
            group["WYA_Anomaly"] > upper_bound
        ]

        lower_outliers = group[
            group["WYA_Anomaly"] < lower_bound
        ]

        print("\nLOW AAR OUTLIERS:")
        print("\nAbove upper bound:")
        print(
            upper_outliers[
                ["Year", "WYA_Anomaly"]
            ].to_string(index=False)
        )

        print("\nBelow lower bound:")
        print(
            lower_outliers[
                ["Year", "WYA_Anomaly"]
            ].to_string(index=False)
        )

        print(f"\nTotal Low AAR outliers: {len(outliers)}")

    print(f"\n{state}")
    print(f"Q1 = {Q1:.3f} °C")
    print(f"Q3 = {Q3:.3f} °C")
    print(f"IQR = {IQR:.3f} °C")
    print(f"Lower bound = {lower_bound:.3f} °C")
    print(f"Upper bound = {upper_bound:.3f} °C")

    if len(outliers) == 0:

        print("No outliers.")

    else:

        outliers["Outlier_Type"] = np.where(
            outliers["WYA_Anomaly"] < lower_bound,
            "Lower outlier",
            "Upper outlier"
        )

        print("\nOutlier years and values:")

        print(
            outliers[
                ["Year", "WYA_Anomaly", "Outlier_Type"]
            ].to_string(index=False)
        )


box = ax.boxplot(
    wya_anomaly_box_data,
    tick_labels=wya_labels,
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

# Box colors
for patch, color in zip(
    box["boxes"],
    colors
):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)

# ============================================================
# Individual points
# Normal observations = filled circles
# Outliers = hollow circles
# ============================================================

np.random.seed(42)

for i, state in enumerate(state_order, start=1):

    group_data = merged.loc[
        merged["AAR_State"] == state,
        ["Year", "WYA_Anomaly"]
    ].dropna().reset_index(drop=True)

    values = group_data["WYA_Anomaly"].to_numpy()

    # Calculate outlier boundaries using 1.5 × IQR
    Q1 = np.percentile(values, 25)
    Q3 = np.percentile(values, 75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    # Identify normal observations and outliers
    normal_mask = (
        (values >= lower_bound) &
        (values <= upper_bound)
    )

    outlier_mask = ~normal_mask

    # Jitter positions
    jitter = np.random.normal(0, 0.04, len(values))
    x = np.full(len(values), i) + jitter

    # Normal observations: filled black circles
    ax.scatter(
        x[normal_mask],
        values[normal_mask],
        color="black",
        alpha=0.6,
        s=35,
        zorder=3
    )

    # Outliers: hollow circles
    ax.scatter(
        x[outlier_mask],
        values[outlier_mask],
        facecolors="none",
        edgecolors="black",
        linewidths=1.0,
        s=35,
        zorder=5
    )

    # Annotate outliers with their years
    outlier_years = group_data.loc[outlier_mask, "Year"]

    for x_pos, y_pos, year in zip(
        x[outlier_mask],
        values[outlier_mask],
        outlier_years
    ):
        ax.annotate(
            str(year),
            (x_pos, y_pos),
            xytext=(0, -15),          # offset from the point
            textcoords="offset points",
            fontsize=9,
            ha="center",
            va="bottom"
        )


# Zero anomaly reference line
ax.axhline(
    0,
    color="gray",
    linestyle="--",
    linewidth=1.5,
    alpha=0.8
)


ax.set_ylabel(
    "Water Year Temperature Anomaly (°C)",
    fontsize=14,
    fontweight="bold"
)


ax.set_title(
    "Water Year Temperature Anomaly by AAR State\n"
    "(1991–2020 baseline)",
    fontsize=16,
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

# Pairwise p-values
p_text = (
    "Welch's t-test\n"
    f"Low AAR vs High AAR: "
    f"{format_p_value(wya_anomaly_tests.iloc[0]['Adjusted_p_value'])}"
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


wya_anomaly_plot_file = OUTPUT_DIR / "WYA_Anomaly_by_AAR_2States.png"


plt.savefig(
    wya_anomaly_plot_file,
    dpi=300,
    bbox_inches="tight"
)


plt.show()

# ============================================================
# 15.6 WYA ANOMALY ANALYSIS WITH OUTLIERS EXCLUDED
# ============================================================

# Identify outliers separately within each AAR state
# using the 1.5 × IQR rule.

outlier_years = []
filtered_merged = merged.copy()

print("\n" + "="*60)
print("WYA TEMPERATURE ANOMALY OUTLIERS EXCLUDED")
print("="*60)

for state in state_order:

    group = merged.loc[
        merged["AAR_State"] == state,
        ["Year", "WYA_Anomaly"]
    ].dropna()

    values = group["WYA_Anomaly"]

    Q1 = values.quantile(0.25)
    Q3 = values.quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    state_outliers = group[
        (group["WYA_Anomaly"] < lower_bound) |
        (group["WYA_Anomaly"] > upper_bound)
    ]

    outlier_years.extend(
        state_outliers["Year"].tolist()
    )

    print(f"\n{state}")
    print(f"Lower bound: {lower_bound:.3f} °C")
    print(f"Upper bound: {upper_bound:.3f} °C")

    if state_outliers.empty:

        print("No outliers identified.")

    else:

        print("Outliers excluded:")

        print(
            state_outliers[
                ["Year", "WYA_Anomaly"]
            ].to_string(index=False)
        )


# Remove outlier years
filtered_merged = filtered_merged[
    ~filtered_merged["Year"].isin(outlier_years)
].copy()


print("\nNumber of observations after excluding outliers:")

for state in state_order:

    n = filtered_merged.loc[
        filtered_merged["AAR_State"] == state,
        "WYA_Anomaly"
    ].dropna().size

    print(f"{state}: n = {n}")

# Recalculate statistics after outlier exclusion

wya_anomaly_stats_excluded = calculate_statistics(
    data=filtered_merged,
    variable="WYA_Anomaly",
    variable_name="Water Year Temperature Anomaly (outliers excluded)"
)


# Welch's t-test after outlier exclusion

wya_anomaly_tests_excluded = perform_pairwise_tests(
    filtered_merged,
    variable="WYA_Anomaly"
)


print("\nWelch's t-test (outliers excluded):")

print(
    wya_anomaly_tests_excluded.to_string(index=False)
)

# ------------------------------------------------------------
# Create statistics table (outliers excluded)
# ------------------------------------------------------------

threshold_stats_excluded = []

for state in state_order:

    values = filtered_merged.loc[
        filtered_merged["AAR_State"] == state,
        "WYA_Anomaly"
    ].dropna()

    mean = values.mean()
    sd = values.std()

    threshold_stats_excluded.append([
        mean,
        sd,
        mean + sd,
        mean - sd
    ])


threshold_table_df_excluded = pd.DataFrame(
    {
        threshold_columns[0]: threshold_stats_excluded[0],
        threshold_columns[1]: threshold_stats_excluded[1]
    },
    index=[
        "Mean (x̄)",
        "Standard deviation (σ)",
        "x̄ + σ",
        "x̄ − σ"
    ]
)


print("\nTemperature anomaly statistics (outliers excluded):")

print(threshold_table_df_excluded)

# Create table image

fig, ax = plt.subplots(figsize=(8, 3.8))

ax.axis("off")


cell_text_excluded = [
    [
        f"{value:.6f}" if pd.notna(value) else "NA"
        for value in row
    ]
    for row in threshold_table_df_excluded.values
]


table_excluded = ax.table(
    cellText=cell_text_excluded,
    rowLabels=threshold_table_df_excluded.index,
    colLabels=threshold_table_df_excluded.columns,
    cellLoc="center",
    rowLoc="center",
    loc="center"
)


table_excluded.auto_set_font_size(False)
table_excluded.set_fontsize(13)
table_excluded.scale(1.15, 1.8)


for (row, col), cell in table_excluded.get_celld().items():

    cell.set_edgecolor("black")
    cell.set_linewidth(1.2)

    if row == 0:

        cell.set_text_props(weight="bold")
        cell.set_facecolor("#E6E6E6")

    elif col == -1:

        cell.set_text_props(weight="bold")
        cell.set_facecolor("#F2F2F2")


ax.set_title(
    "Water Year Temperature Anomaly Statistics by AAR State\n"
    "(1991–2020 baseline; outliers excluded)",
    fontsize=16,
    fontweight="bold",
    pad=20
)


plt.tight_layout()


threshold_table_file_excluded = OUTPUT_DIR / (
    "WYA_Anomaly_Temperature_Threshold_Table_2States_Outliers_Excluded.png"
)


plt.savefig(
    threshold_table_file_excluded,
    dpi=300,
    bbox_inches="tight"
)


plt.close(fig)


# Export CSV

threshold_table_csv_excluded = OUTPUT_DIR / (
    "WYA_Anomaly_Temperature_Threshold_Table_2States_Outliers_Excluded.csv"
)


threshold_table_df_excluded.to_csv(
    threshold_table_csv_excluded
)

# ------------------------------------------------------------
# Create boxplot (outliers excluded)
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 6))


wya_anomaly_box_data_excluded = [
    filtered_merged.loc[
        filtered_merged["AAR_State"] == state,
        "WYA_Anomaly"
    ].dropna()
    for state in state_order
]


box_excluded = ax.boxplot(
    wya_anomaly_box_data_excluded,
    tick_labels=wya_labels,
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


# Box colors

for patch, color in zip(
    box_excluded["boxes"],
    colors
):

    patch.set_facecolor(color)
    patch.set_alpha(0.7)


# Individual points

np.random.seed(42)

for i, group in enumerate(
    wya_anomaly_box_data_excluded,
    start=1
):

    jitter = np.random.normal(
        0,
        0.04,
        size=len(group)
    )

    ax.scatter(
        np.full(len(group), i) + jitter,
        group,
        color="black",
        alpha=0.6,
        s=35,
        zorder=3
    )


# Zero anomaly reference line

ax.axhline(
    0,
    color="gray",
    linestyle="--",
    linewidth=1.5,
    alpha=0.8
)


ax.set_ylabel(
    "Water Year Temperature Anomaly (°C)",
    fontsize=14,
    fontweight="bold"
)


ax.set_title(
    "Water Year Temperature Anomaly by AAR State\n"
    "(1991–2020 baseline; outliers excluded)",
    fontsize=16,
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


# Pairwise p-values

p_text_excluded = (
    "Welch's t-test (outliers excluded)\n"
    f"Low AAR vs High AAR: "
    f"{format_p_value(wya_anomaly_tests_excluded.iloc[0]['Adjusted_p_value'])}"
)


ax.text(
    0.98,
    0.98,
    p_text_excluded,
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


wya_anomaly_plot_file_excluded = OUTPUT_DIR / (
    "WYA_Anomaly_by_AAR_2States_Outliers_Excluded.png"
)


plt.savefig(
    wya_anomaly_plot_file_excluded,
    dpi=300,
    bbox_inches="tight"
)


plt.show()

# ------------------------------------------------------------
# Export sensitivity-analysis statistics and test results
# ------------------------------------------------------------

wya_anomaly_stats_excluded_file = OUTPUT_DIR / (
    "WYA_Anomaly_Statistics_2States_Outliers_Excluded.csv"
)


wya_anomaly_stats_excluded.to_csv(
    wya_anomaly_stats_excluded_file,
    index=False
)


wya_anomaly_tests_excluded_file = OUTPUT_DIR / (
    "WYA_Anomaly_Ttest_2States_Outliers_Excluded.csv"
)


wya_anomaly_tests_excluded.to_csv(
    wya_anomaly_tests_excluded_file,
    index=False
)


print("\nFiles saved for outlier-excluded analysis:")

print(wya_anomaly_plot_file_excluded)
print(threshold_table_file_excluded)
print(threshold_table_csv_excluded)
print(wya_anomaly_stats_excluded_file)
print(wya_anomaly_tests_excluded_file)

# ============================================================
# 16. PLOT APRIL SWE
# ============================================================

fig, ax = plt.subplots(
    figsize=(9, 6)
)


swe_box_data = [
    merged.loc[
        merged["AAR_State"] == state,
        "April_SWE_mm"
    ].dropna()
    for state in state_order
]


box = ax.boxplot(
    swe_box_data,
    tick_labels=wya_labels,
    patch_artist=True,
    widths=0.55,
    showmeans=True,
    meanprops={
        "marker": "D",
        "markerfacecolor": "black",
        "markeredgecolor": "black",
        "markersize": 6
    }
)


for patch, color in zip(
    box["boxes"],
    colors
):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)


# Individual points
np.random.seed(42)

for i, group in enumerate(
    swe_box_data,
    start=1
):

    jitter = np.random.normal(
        0,
        0.04,
        size=len(group)
    )

    ax.scatter(
        np.full(len(group), i) + jitter,
        group,
        color="black",
        alpha=0.6,
        s=35,
        zorder=3
    )


ax.set_ylabel(
    "April Snow Water Equivalent (mm)",
    fontsize=14,
    fontweight="bold"
)

ax.set_title(
    "April Mean SWE by AAR State (Hogg Pass)",
    fontsize=16,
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

# Pairwise p-values
p_text = (
    "Welch's t-test\n"
    f"Low AAR vs High AAR: "
    f"{format_p_value(swe_tests.iloc[0]['Adjusted_p_value'])}"
)


ax.text(
    0.02,
    0.98,
    p_text,
    transform=ax.transAxes,
    fontsize=10,
    verticalalignment="top",
    horizontalalignment="left",
    bbox=dict(
        boxstyle="round",
        facecolor="white",
        alpha=0.85,
        edgecolor="gray"
    )
)

plt.tight_layout()


swe_plot_file = OUTPUT_DIR / "April_SWE_by_AAR_2States.png"

plt.savefig(
    swe_plot_file,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 16.5 PLOT MAY 1st SWE
# ============================================================

fig, ax = plt.subplots(
    figsize=(9, 6)
)


may_swe_box_data = [
    merged.loc[
        merged["AAR_State"] == state,
        "May_1_SWE_mm"
    ].dropna()
    for state in state_order
]


box = ax.boxplot(
    may_swe_box_data,
    tick_labels=wya_labels,
    patch_artist=True,
    widths=0.55,
    showmeans=True,
    meanprops={
        "marker": "D",
        "markerfacecolor": "black",
        "markeredgecolor": "black",
        "markersize": 6
    }
)


for patch, color in zip(
    box["boxes"],
    colors
):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)


# Individual points
np.random.seed(42)

for i, group in enumerate(
    may_swe_box_data,
    start=1
):

    jitter = np.random.normal(
        0,
        0.04,
        size=len(group)
    )

    ax.scatter(
        np.full(len(group), i) + jitter,
        group,
        color="black",
        alpha=0.6,
        s=35,
        zorder=3
    )


ax.set_ylabel(
    "May 1st Snow Water Equivalent (mm)",
    fontsize=14,
    fontweight="bold"
)

ax.set_title(
    "May 1st SWE by AAR State (Hogg Pass)",
    fontsize=16,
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

# Pairwise p-values
p_text = (
    "Welch's t-test\n"
    f"Low AAR vs High AAR: "
    f"{format_p_value(may_swe_tests.iloc[0]['Adjusted_p_value'])}"
)


ax.text(
    0.02,
    0.98,
    p_text,
    transform=ax.transAxes,
    fontsize=10,
    verticalalignment="top",
    horizontalalignment="left",
    bbox=dict(
        boxstyle="round",
        facecolor="white",
        alpha=0.85,
        edgecolor="gray"
    )
)

plt.tight_layout()


may_swe_plot_file = OUTPUT_DIR / "May_1st_SWE_by_AAR_2States_Hogg_Pass.png"

plt.savefig(
    may_swe_plot_file,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 17. PRINT FINAL SUMMARY
# ============================================================

print("\n" + "="*60)
print("ANALYSIS COMPLETE")
print("="*60)

print(f"\nWYA figure:")
print(wya_plot_file)

print(f"\nApril SWE figure:")
print(swe_plot_file)

print(f"\nMay 1st SWE figure (Hogg Pass):")
print(may_swe_plot_file)

print(f"\nStatistics:")
print(statistics_file)