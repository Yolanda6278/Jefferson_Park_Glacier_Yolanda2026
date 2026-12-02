# ============================================================
# Regional glacier AAR modelling using raw annual AAR
#
# Workflow:
# 1. Read annual AAR for five Oregon glaciers.
# 2. Calculate equal-weighted regional mean AAR and inter-glacier SD.
# 3. Read regional BCSD5 monthly temperature for all 231 models.
# 4. Calculate Water-Year (Oct-Sep) temperature for each model.
# 5. Calculate a common-baseline temperature anomaly.
# 6. Regress regional annual AAR against historical BCSD5 ensemble-mean
#    Water-Year temperature anomaly.
# 7. Apply the historical regression to each model in each RCP for 2027-2099.
# 8. Export figures, annual data, model-level projections and statistics.
#
# IMPORTANT:
# - This script uses RAW annual AAR, not the 7-year rolling mean.
# - Regional AAR is an equal-weighted mean of available glaciers.
# - By default, at least 3 glaciers must have valid AAR for a year to be
#   included in the regional regression. Change MIN_GLAClERS_PER_YEAR below
#   if a different rule is justified.
# - Temperature anomalies are referenced to the BCSD5 1991-2020 mean.
#   A fixed temperature offset changes the regression intercept only;
#   it does not change the fitted slope, r, R2, p-value, RMSE or predictions
#   when the same offset is applied consistently to historical and future data.
# - The 5th-95th percentile AAR envelope represents BCSD5 climate-model
#   spread only. It does NOT include regression-parameter uncertainty,
#   glacier-specific uncertainty, or structural model uncertainty.
# ============================================================

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import linregress

# ============================================================
# 1. FILE PATHS / SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

# AAR input used in plot_original_AAR.py
AAR_FILE = BASE_DIR / "all_AAR.csv"

# Regional BCSD5 SpatialStat files
BCSD5_DIR = BASE_DIR / "bcsd5_regional" / "bcsd5"
TAS_FILE = BCSD5_DIR / "tas_SpatialStat_mean.csv"
PROJECTION_NAMES_FILE = BCSD5_DIR / "COLS_SpatialStat.txt"

# Output
OUT_DIR = BASE_DIR / "output_raw_regional_AAR_modelling"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# AAR / projection periods
AAR_START = 1985
AAR_END = 2026
FUTURE_START = 2027
FUTURE_END = 2099

# BCSD5 anomaly baseline. This is a reference offset, not a fitted parameter.
BASELINE_START = 1991
BASELINE_END = 2020

# Require this many glaciers to contribute to a year's regional mean
# before that year is used in the regression.
MIN_GLAClERS_PER_YEAR = 3

# Keep False to retain unconstrained linear predictions.
# Linear regression can predict AAR < 0 or > 1; do not clip silently.
CLIP_MODELLED_AAR = False

# If True, the future output also contains 5th/95th percentiles of the
# modelled AAR values obtained by applying the regression to each BCSD5 model.
SAVE_MODEL_LEVEL_FUTURE = True

# Glacier columns and plotting colours
GLACIER_COLUMNS = {
    "Hayden Glacier": "Hayden_AAR_interp",
    "Collier Glacier": "Collier_AAR_interp",
    "Eliot Glacier": "Eliot_AAR_interp",
    "Reid Glacier": "Reid_AAR_interp",
    "Jefferson Park Glacier": "Jefferson_AAR_interp",
}

GLACIER_COLORS = {
    "Hayden Glacier": "#0072B2",
    "Collier Glacier": "#E69F00",
    "Eliot Glacier": "#009E73",
    "Reid Glacier": "#CC79A7",
    "Jefferson Park Glacier": "#333333",
}

RCP_ORDER = ["RCP 2.6", "RCP 4.5", "RCP 6.0", "RCP 8.5"]
RCP_COLORS = {
    "RCP 2.6": "#0072B2",
    "RCP 4.5": "#E69F00",
    "RCP 6.0": "#009E73",
    "RCP 8.5": "#D55E00",
}

# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def read_projection_names(path):
    """Read model names from COLS_SpatialStat.txt, ignoring blank/comment lines."""
    names = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            cleaned = line.split("#")[0].strip()
            if cleaned:
                # Some versions of the file may have multiple whitespace-
                # separated fields per line. The first token is the model name.
                names.append(cleaned.split()[0])
    return names


def identify_rcp(model_name):
    """Return the RCP label encoded in a BCSD5 model/projection name."""
    name = str(model_name).lower().replace(".", "")
    if "rcp26" in name:
        return "RCP 2.6"
    if "rcp45" in name:
        return "RCP 4.5"
    if "rcp60" in name:
        return "RCP 6.0"
    if "rcp85" in name:
        return "RCP 8.5"
    return None


def calculate_water_year(monthly_df, value_columns):
    """
    Calculate October-September mean temperature.
    October-December are assigned to the following Water Year.
    Only complete 12-month Water Years are retained.
    """
    monthly_df = monthly_df.copy()
    monthly_df["Water_Year"] = np.where(
        monthly_df["Month"] >= 10,
        monthly_df["Year"] + 1,
        monthly_df["Year"],
    )

    grouped = monthly_df.groupby("Water_Year")
    wy_mean = grouped[value_columns].mean()
    month_count = grouped["Month"].nunique()

    # Require all 12 calendar months in each Water Year.
    complete_years = month_count[month_count == 12].index
    wy_mean = wy_mean.loc[wy_mean.index.isin(complete_years)].sort_index()
    wy_mean.index = wy_mean.index.astype(int)
    wy_mean.index.name = "Year"
    return wy_mean


def regression_statistics(x, y, regression):
    """Return common regression statistics and residual diagnostics."""
    y_pred = regression.slope * x + regression.intercept
    residuals = y - y_pred
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    bias_model_minus_observed = float(np.mean(y_pred - y))

    return {
        "N": int(len(x)),
        "Slope_AAR_per_degC": float(regression.slope),
        "Intercept": float(regression.intercept),
        "r": float(regression.rvalue),
        "R_squared": float(regression.rvalue ** 2),
        "p_value": float(regression.pvalue),
        "Slope_SE": float(regression.stderr),
        "Intercept_SE": float(regression.intercept_stderr),
        "RMSE_AAR": rmse,
        "Bias_Model_minus_Observed_AAR": bias_model_minus_observed,
    }


def plot_AAR_series(ax, years, values, color, linewidth=2.0, label=None, zorder=3):
    """
    Plot a series with solid lines between consecutive years and dashed
    lines across gaps. No interpolation is performed.
    """
    years = np.asarray(years, dtype=float)
    values = np.asarray(values, dtype=float)
    valid = np.where(np.isfinite(values))[0]

    first_segment = True
    for j in range(len(valid) - 1):
        i1, i2 = valid[j], valid[j + 1]
        linestyle = "-" if (i2 == i1 + 1 and years[i2] - years[i1] == 1) else "--"

        ax.plot(
            [years[i1], years[i2]],
            [values[i1], values[i2]],
            color=color,
            linewidth=linewidth,
            linestyle=linestyle,
            label=label if first_segment else None,
            zorder=zorder,
        )
        first_segment = False

    # If only one valid point exists, still show it.
    if len(valid) == 1:
        ax.plot(
            years[valid[0]], values[valid[0]],
            marker="o", color=color, linestyle="None",
            label=label, zorder=zorder,
        )


def save_figure(fig, stem):
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.show()
    plt.close(fig)


# ============================================================
# 3. READ RAW ANNUAL AAR AND CALCULATE REGIONAL MEAN
# ============================================================

if not AAR_FILE.exists():
    raise FileNotFoundError(f"AAR file not found: {AAR_FILE}")

aar = pd.read_csv(AAR_FILE)
aar.columns = aar.columns.astype(str).str.strip()

if "YEAR" not in aar.columns:
    raise KeyError(
        f"'YEAR' column not found in {AAR_FILE.name}. "
        f"Available columns: {aar.columns.tolist()}"
    )

required_aar_columns = list(GLACIER_COLUMNS.values())
missing_aar_columns = [c for c in required_aar_columns if c not in aar.columns]
if missing_aar_columns:
    raise KeyError(
        "Missing glacier AAR columns in all_AAR.csv: "
        + ", ".join(missing_aar_columns)
    )

aar["YEAR"] = pd.to_numeric(aar["YEAR"], errors="coerce")
for col in required_aar_columns:
    aar[col] = pd.to_numeric(aar[col], errors="coerce")

aar = aar.dropna(subset=["YEAR"]).copy()
aar["YEAR"] = aar["YEAR"].astype(int)
aar = aar.sort_values("YEAR").drop_duplicates("YEAR", keep="last")
aar = aar[(aar["YEAR"] >= AAR_START) & (aar["YEAR"] <= AAR_END)].copy()

# Check that AAR values are fractions between 0 and 1.
all_aar_values = aar[required_aar_columns].to_numpy(dtype=float)
finite_aar = all_aar_values[np.isfinite(all_aar_values)]
if finite_aar.size and (finite_aar.min() < 0 or finite_aar.max() > 1.5):
    warnings.warn(
        "Some AAR values are outside the expected 0-1 range. "
        "Check whether the input data are fractions or percentages."
    )

# Regional arithmetic mean and sample standard deviation across available glaciers.
aar["Regional_Mean_AAR"] = aar[required_aar_columns].mean(axis=1, skipna=True)
aar["Regional_SD_AAR"] = aar[required_aar_columns].std(axis=1, skipna=True, ddof=1)
aar["N_Glaciers"] = aar[required_aar_columns].count(axis=1)

aar["Regional_Upper_1SD"] = aar["Regional_Mean_AAR"] + aar["Regional_SD_AAR"]
aar["Regional_Lower_1SD"] = aar["Regional_Mean_AAR"] - aar["Regional_SD_AAR"]

# Keep the lower/upper bounds within the physical plotting range only.
# The original SD values are retained in the CSV without clipping.
aar.to_csv(OUT_DIR / "Regional_AAR_Raw_Annual.csv", index=False)

print("\n=== Regional annual AAR ===")
print(f"Years: {aar['YEAR'].min()}-{aar['YEAR'].max()}")
print(f"Glaciers included: {len(GLACIER_COLUMNS)}")
print("Annual number of contributing glaciers:")
print(aar["N_Glaciers"].value_counts().sort_index().to_string())

# ============================================================
# 4. READ REGIONAL BCSD5 MONTHLY TEMPERATURE
# ============================================================

for path in [TAS_FILE, PROJECTION_NAMES_FILE]:
    if not path.exists():
        raise FileNotFoundError(
            f"Required BCSD5 file not found: {path}\n"
            "Check BCSD5_DIR at the top of the script."
        )

tas_raw = pd.read_csv(TAS_FILE, header=None)

if tas_raw.shape[1] < 3:
    raise ValueError(
        f"{TAS_FILE.name} has only {tas_raw.shape[1]} columns; "
        "expected Year, Month and model columns."
    )

projection_names = read_projection_names(PROJECTION_NAMES_FILE)
temperature_columns = list(tas_raw.columns[2:])

if len(projection_names) != len(temperature_columns):
    raise ValueError(
        "Projection-name count does not match the number of temperature "
        f"columns: {len(projection_names)} names vs "
        f"{len(temperature_columns)} data columns."
    )

tas = tas_raw.copy()
tas = tas.rename(columns={0: "Year", 1: "Month"})
tas["Year"] = pd.to_numeric(tas["Year"], errors="coerce")
tas["Month"] = pd.to_numeric(tas["Month"], errors="coerce")
tas = tas.dropna(subset=["Year", "Month"]).copy()
tas["Year"] = tas["Year"].astype(int)
tas["Month"] = tas["Month"].astype(int)

if not tas["Month"].between(1, 12).all():
    raise ValueError("Month column contains values outside 1-12.")

tas.columns = ["Year", "Month"] + projection_names
tas[projection_names] = tas[projection_names].apply(
    pd.to_numeric, errors="coerce"
)

print("\n=== Regional BCSD5 dataset ===")
print(f"Monthly rows: {len(tas)}")
print(f"Number of model columns: {len(projection_names)}")

# Calculate monthly-to-Water-Year mean for each model.
wya = calculate_water_year(tas, projection_names)

# Identify RCP model groups.
rcp_groups = {rcp: [] for rcp in RCP_ORDER}
unidentified_models = []

for model in projection_names:
    rcp = identify_rcp(model)
    if rcp is None:
        unidentified_models.append(model)
    else:
        rcp_groups[rcp].append(model)

if unidentified_models:
    warnings.warn(
        f"{len(unidentified_models)} model names could not be assigned to "
        "an RCP. They will be excluded from RCP-specific projections."
    )

for rcp in RCP_ORDER:
    print(f"{rcp}: {len(rcp_groups[rcp])} models")
    if len(rcp_groups[rcp]) == 0:
        raise ValueError(
            f"No BCSD5 models identified for {rcp}. "
            "Check the naming convention in COLS_SpatialStat.txt."
        )

# ============================================================
# 5. TEMPERATURE ANOMALIES AND ENSEMBLE MEANS
# ============================================================

baseline_data = wya.loc[BASELINE_START:BASELINE_END]

if baseline_data.empty:
    raise ValueError(
        f"No complete BCSD5 Water Years in baseline period "
        f"{BASELINE_START}-{BASELINE_END}."
    )

# Use a single common reference value: the all-model ensemble mean over
# the baseline period. A constant offset does not change the linear model.
all_model_baseline = np.nanmean(
    baseline_data[projection_names].to_numpy(dtype=float)
)
wya_anomaly = wya - all_model_baseline

# Historical predictor: all-model ensemble mean temperature anomaly.
historical_ensemble_mean = wya_anomaly[projection_names].mean(axis=1)

# RCP-specific ensemble means and model-level anomaly series.
rcp_temperature_mean = {}
rcp_temperature_5th = {}
rcp_temperature_95th = {}

for rcp, models in rcp_groups.items():
    rcp_temperature_mean[rcp] = wya_anomaly[models].mean(axis=1)
    rcp_temperature_5th[rcp] = wya_anomaly[models].quantile(0.05, axis=1)
    rcp_temperature_95th[rcp] = wya_anomaly[models].quantile(0.95, axis=1)

# Save processed temperature inputs.
wya_anomaly.to_csv(
    OUT_DIR / "Regional_BCSD5_WY_Temperature_Anomaly_All_Models.csv"
)

pd.DataFrame({
    rcp: rcp_temperature_mean[rcp] for rcp in RCP_ORDER
}).to_csv(OUT_DIR / "Regional_BCSD5_WY_Temperature_Anomaly_RCP_Means.csv")

print("\n=== Temperature baseline ===")
print(
    f"BCSD5 all-model WY baseline ({BASELINE_START}-{BASELINE_END}): "
    f"{all_model_baseline:.3f} °C"
)

# ============================================================
# 6. HISTORICAL REGIONAL AAR-TEMPERATURE REGRESSION
# ============================================================

historical_temperature = historical_ensemble_mean.loc[AAR_START:AAR_END]

historical = aar.merge(
    historical_temperature.rename("BCSD5_Ensemble_Mean_WY_Temperature_Anomaly"),
    left_on="YEAR",
    right_index=True,
    how="left",
)

# Require both valid regional AAR and the configured minimum number of glaciers.
fitdata = historical.dropna(
    subset=["Regional_Mean_AAR", "BCSD5_Ensemble_Mean_WY_Temperature_Anomaly"]
).copy()

fitdata = fitdata[
    fitdata["N_Glaciers"] >= MIN_GLAClERS_PER_YEAR
].copy()

if len(fitdata) < 3:
    raise ValueError(
        f"Only {len(fitdata)} overlapping years meet the minimum glacier "
        "coverage requirement. Reduce MIN_GLAClERS_PER_YEAR or check inputs."
    )

reg = linregress(
    fitdata["BCSD5_Ensemble_Mean_WY_Temperature_Anomaly"].to_numpy(),
    fitdata["Regional_Mean_AAR"].to_numpy(),
)

slope = reg.slope
intercept = reg.intercept
r2 = reg.rvalue ** 2

stats = regression_statistics(
    fitdata["BCSD5_Ensemble_Mean_WY_Temperature_Anomaly"].to_numpy(),
    fitdata["Regional_Mean_AAR"].to_numpy(),
    reg,
)

# Modelled historical AAR for all years with a temperature value.
historical["Modelled_Regional_AAR"] = (
    slope * historical["BCSD5_Ensemble_Mean_WY_Temperature_Anomaly"] + intercept
)

if CLIP_MODELLED_AAR:
    historical["Modelled_Regional_AAR"] = historical[
        "Modelled_Regional_AAR"
    ].clip(0, 1)

stats.update({
    "Predictor": "Regional BCSD5 all-model ensemble-mean WY temperature anomaly",
    "AAR_Response": "Equal-weighted raw annual regional mean AAR",
    "Calibration_Start_Year": int(fitdata["YEAR"].min()),
    "Calibration_End_Year": int(fitdata["YEAR"].max()),
    "Minimum_Glaciers_Per_Year": MIN_GLAClERS_PER_YEAR,
    "Temperature_Baseline_Start": BASELINE_START,
    "Temperature_Baseline_End": BASELINE_END,
    "BCSD5_Temperature_Baseline_C": all_model_baseline,
    "Clip_AAR_0_1": CLIP_MODELLED_AAR,
})

pd.DataFrame([stats]).to_csv(
    OUT_DIR / "Regional_AAR_Temperature_Regression_Statistics.csv",
    index=False,
)
historical.to_csv(
    OUT_DIR / "Regional_AAR_Historical_Measured_and_Modelled.csv",
    index=False,
)
fitdata.to_csv(
    OUT_DIR / "Regional_AAR_Historical_Regression_Input.csv",
    index=False,
)

print("\n=== Regional AAR vs BCSD5 WY temperature ===")
print(f"Regression years: {fitdata['YEAR'].min()}-{fitdata['YEAR'].max()}")
print(f"N = {stats['N']}")
print(f"Mean AAR = {slope:.6f} * Temperature anomaly + {intercept:.6f}")
print(f"r = {reg.rvalue:.4f}")
print(f"R² = {r2:.4f}")
print(f"p = {reg.pvalue:.6g}")
print(f"RMSE = {stats['RMSE_AAR']:.4f}")
print(f"Bias (model - observed) = {stats['Bias_Model_minus_Observed_AAR']:.4f}")

# ============================================================
# 7. FUTURE REGIONAL AAR PROJECTIONS, 2027-2099
# ============================================================

future_years = np.arange(FUTURE_START, FUTURE_END + 1)
future = pd.DataFrame(index=future_years)
future.index.name = "Year"

future_modelled_by_rcp = {}

for rcp in RCP_ORDER:
    models = rcp_groups[rcp]

    # Model-level future temperature anomalies.
    temp_models = wya_anomaly.loc[FUTURE_START:FUTURE_END, models].copy()

    # Apply the historical AAR-temperature regression to every model.
    aar_models = slope * temp_models + intercept

    if CLIP_MODELLED_AAR:
        aar_models = aar_models.clip(0, 1)

    future_modelled_by_rcp[rcp] = aar_models

    # Ensemble statistics based on modelled AAR, not by assuming the
    # temperature percentile order is also the AAR percentile order.
    future[f"{rcp}_Temperature_Mean"] = temp_models.mean(axis=1)
    future[f"{rcp}_Temperature_5th"] = temp_models.quantile(0.05, axis=1)
    future[f"{rcp}_Temperature_95th"] = temp_models.quantile(0.95, axis=1)

    future[f"{rcp}_Modelled_AAR_Mean"] = aar_models.mean(axis=1)
    future[f"{rcp}_Modelled_AAR_5th"] = aar_models.quantile(0.05, axis=1)
    future[f"{rcp}_Modelled_AAR_95th"] = aar_models.quantile(0.95, axis=1)

# Combine model-level projections in one CSV with RCP and model identifiers.
if SAVE_MODEL_LEVEL_FUTURE:
    model_level_frames = []
    for rcp, model_df in future_modelled_by_rcp.items():
        long_df = (
            model_df.rename_axis("Year")
            .reset_index()
            .melt(id_vars="Year", var_name="Model", value_name="Modelled_AAR")
        )
        long_df["RCP"] = rcp
        model_level_frames.append(long_df)

    model_level_future = pd.concat(model_level_frames, ignore_index=True)
    model_level_future.to_csv(
        OUT_DIR / "Regional_AAR_Future_Model_Level_Projections.csv",
        index=False,
    )

future.to_csv(
    OUT_DIR / "Regional_AAR_Future_Projections_2027_2099.csv"
)

# ============================================================
# 8. PLOT 1 — RAW ANNUAL REGIONAL AAR AND INDIVIDUAL GLACIERS
# ============================================================

fig, ax = plt.subplots(figsize=(16, 8))

ax.axhspan(0.6, 1.0, color="green", alpha=0.12, zorder=0)
ax.axhspan(0.0, 0.3, color="red", alpha=0.12, zorder=0)
ax.axhline(0.6, color="green", linewidth=1.2, alpha=0.6, zorder=1)
ax.axhline(0.3, color="red", linewidth=1.2, alpha=0.6, zorder=1)

# Regional inter-glacier spread (mean ± 1 SD).
lower = aar["Regional_Lower_1SD"].clip(lower=0)
upper = aar["Regional_Upper_1SD"].clip(upper=1)
ax.fill_between(
    aar["YEAR"], lower, upper,
    color="grey", alpha=0.22,
    label="Regional mean ± 1 SD",
    zorder=2,
)

# Individual glacier raw annual AAR.
for glacier, column in GLACIER_COLUMNS.items():
    plot_AAR_series(
        ax,
        aar["YEAR"],
        aar[column],
        GLACIER_COLORS[glacier],
        linewidth=1.8,
        label=glacier,
        zorder=3,
    )

# Regional mean.
ax.plot(
    aar["YEAR"],
    aar["Regional_Mean_AAR"],
    color="black",
    linestyle="--",
    linewidth=3,
    label="Regional mean AAR",
    zorder=5,
)

ax.text(1986, 0.92, "AAR > 0.6", color="darkgreen", fontsize=12, fontweight="bold")
ax.text(1986, 0.055, "AAR < 0.3", color="darkred", fontsize=12, fontweight="bold")

ax.set_title(
    "Regional Comparison of Raw Annual AAR",
    fontsize=18,
    fontweight="bold",
    pad=15,
)
ax.set_xlabel("Year", fontsize=14, fontweight="bold")
ax.set_ylabel("AAR", fontsize=14, fontweight="bold")
ax.set_ylim(0, 1)
ax.set_xlim(AAR_START, AAR_END)
ax.set_xticks(np.arange(AAR_START, AAR_END + 1, 5))
ax.tick_params(axis="both", labelsize=12)
ax.grid(True, linestyle="--", alpha=0.25)
ax.legend(loc="upper right", fontsize=10, frameon=True, framealpha=0.95)

save_figure(fig, "Regional_Raw_Annual_AAR_Comparison")

# ============================================================
# 9. PLOT 2 — HISTORICAL REGIONAL AAR VS BCSD5-MODELLED AAR
# ============================================================

fig, ax = plt.subplots(figsize=(14, 7))

ax.axhspan(0.6, 1.0, color="green", alpha=0.12, zorder=0)
ax.axhspan(0.0, 0.3, color="red", alpha=0.12, zorder=0)
ax.axhline(0.6, color="green", linewidth=1.0, alpha=0.5)
ax.axhline(0.3, color="red", linewidth=1.0, alpha=0.5)

ax.plot(
    historical["YEAR"],
    historical["Regional_Mean_AAR"],
    color="black",
    marker="o",
    markersize=4,
    linewidth=1.7,
    label="Measured regional mean AAR",
    zorder=4,
)

ax.plot(
    historical["YEAR"],
    historical["Modelled_Regional_AAR"],
    color="#e4921f",
    linestyle="--",
    linewidth=2.2,
    label="Modelled regional AAR",
    zorder=3,
)

stats_text = (
    "Historical temperature–AAR regression\n"
    f"AAR = {slope:.3f}T + {intercept:.3f}\n"
    f"r = {reg.rvalue:.3f}; R² = {r2:.3f}\n"
    f"p = {reg.pvalue:.3g}\n"
    f"RMSE = {stats['RMSE_AAR']:.3f}\n"
    f"N = {stats['N']}"
)
ax.text(
    0.02, 0.98, stats_text,
    transform=ax.transAxes,
    ha="left", va="top",
    fontsize=10,
    bbox=dict(boxstyle="round", facecolor="white", edgecolor="grey", alpha=0.9),
)

ax.set_title(
    f"Measured vs Modelled Regional AAR ({AAR_START}-{AAR_END})",
    fontsize=15,
    fontweight="bold",
)
ax.set_xlabel("Year", fontsize=12, fontweight="bold")
ax.set_ylabel("Regional mean AAR", fontsize=12, fontweight="bold")
ax.set_xlim(AAR_START, AAR_END)
ax.set_ylim(0, 1)
ax.set_xticks(np.arange(AAR_START, AAR_END + 1, 5))
ax.grid(True, linestyle="--", alpha=0.3)
ax.legend(loc="upper right", fontsize=10, frameon=True)

save_figure(fig, "Regional_Raw_AAR_Historical_Measured_vs_Modelled")

# ============================================================
# 10. PLOT 3 — HISTORICAL + FUTURE REGIONAL AAR, FOUR RCPs
# ============================================================

fig, ax = plt.subplots(figsize=(16, 8))

ax.fill_between(
    [AAR_START, FUTURE_START], 0, 0.3,
    color="red", alpha=0.10, zorder=0,
)
ax.fill_between(
    [AAR_START, FUTURE_START], 0.6, 1,
    color="green", alpha=0.10, zorder=0,
)
ax.fill_between(
    [FUTURE_START, FUTURE_END], 0, 0.3,
    facecolor="none", edgecolor="red", hatch="///",
    linewidth=0, alpha=0.30, zorder=0,
)
ax.fill_between(
    [FUTURE_START, FUTURE_END], 0.6, 1,
    facecolor="none", edgecolor="green", hatch="///",
    linewidth=0, alpha=0.30, zorder=0,
)

ax.axhline(0.3, color="red", linewidth=1, alpha=0.5)
ax.axhline(0.6, color="green", linewidth=1, alpha=0.5)

# Observed regional AAR.
ax.plot(
    historical["YEAR"],
    historical["Regional_Mean_AAR"],
    color="black",
    marker="o",
    markersize=3.5,
    linewidth=1.6,
    label="Measured regional mean AAR",
    zorder=4,
)

# Historical fitted values.
ax.plot(
    historical["YEAR"],
    historical["Modelled_Regional_AAR"],
    color="#e4921f",
    linestyle="--",
    linewidth=2.0,
    label="Historical modelled regional AAR",
    zorder=3,
)

# Future RCP means and BCSD5 model spread.
for rcp in RCP_ORDER:
    mean = future[f"{rcp}_Modelled_AAR_Mean"]
    lo = future[f"{rcp}_Modelled_AAR_5th"]
    hi = future[f"{rcp}_Modelled_AAR_95th"]

    ax.plot(
        future.index,
        mean,
        color=RCP_COLORS[rcp],
        linewidth=2.2,
        label=f"{rcp} modelled regional AAR",
        zorder=4,
    )
    ax.fill_between(
        future.index,
        np.minimum(lo, hi),
        np.maximum(lo, hi),
        color=RCP_COLORS[rcp],
        alpha=0.12,
        linewidth=0,
        zorder=2,
    )

ax.axvline(FUTURE_START, color="grey", linestyle=":", linewidth=1.5)
ax.text(FUTURE_START + 1, 0.97, "Future projections", color="dimgray", fontsize=10, va="top")

stats_text = (
    "Historical temperature–AAR regression\n"
    f"R² = {r2:.3f}; p = {reg.pvalue:.3g}\n"
    f"RMSE = {stats['RMSE_AAR']:.3f}\n"
    f"N = {stats['N']}\n\n"
    "Shading: 5th-95th percentile BCSD5 model spread"
)
ax.text(
    0.02, 0.98, stats_text,
    transform=ax.transAxes,
    ha="left", va="top",
    fontsize=9.5,
    bbox=dict(boxstyle="round", facecolor="white", edgecolor="grey", alpha=0.9),
)

ax.set_title(
    "Historical and Projected Regional AAR (Raw Annual Model)",
    fontsize=16,
    fontweight="bold",
)
ax.set_xlabel("Year", fontsize=13, fontweight="bold")
ax.set_ylabel("Regional mean AAR", fontsize=13, fontweight="bold")
ax.set_xlim(AAR_START, FUTURE_END)
ax.set_ylim(0, 1)
ax.set_xticks(np.arange(1990, FUTURE_END + 1, 10))
ax.grid(True, linestyle="--", alpha=0.3)
ax.legend(loc="upper right", fontsize=9, frameon=True, ncol=2)

save_figure(fig, "Regional_Raw_AAR_Historical_and_Future_2027_2099")

# ============================================================
# 11. PLOT 4 — FOUR-PANEL RCP FUTURE PROJECTIONS
# ============================================================

fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharex=True, sharey=True)
axes = axes.flatten()

for ax, rcp in zip(axes, RCP_ORDER):
    mean = future[f"{rcp}_Modelled_AAR_Mean"]
    lo = future[f"{rcp}_Modelled_AAR_5th"]
    hi = future[f"{rcp}_Modelled_AAR_95th"]

    ax.axhspan(0.0, 0.3, color="red", alpha=0.10, zorder=0)
    ax.axhspan(0.6, 1.0, color="green", alpha=0.10, zorder=0)
    ax.axhline(0.3, color="red", linewidth=1, alpha=0.5)
    ax.axhline(0.6, color="green", linewidth=1, alpha=0.5)

    ax.plot(
        future.index,
        mean,
        color=RCP_COLORS[rcp],
        linewidth=2.2,
        label=f"{rcp} ensemble mean",
    )
    ax.fill_between(
        future.index,
        np.minimum(lo, hi),
        np.maximum(lo, hi),
        color=RCP_COLORS[rcp],
        alpha=0.18,
        label="5th-95th percentile model spread",
    )

    ax.set_title(rcp, fontsize=13, fontweight="bold")
    ax.set_xlim(FUTURE_START, FUTURE_END)
    ax.set_ylim(0, 1)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="best", fontsize=8, frameon=True)

for ax in axes[2:]:
    ax.set_xlabel("Year", fontsize=11, fontweight="bold")
for ax in axes[::2]:
    ax.set_ylabel("Regional mean AAR", fontsize=11, fontweight="bold")

fig.suptitle(
    "Regional Future AAR Projection by RCP (2027-2099)",
    fontsize=16,
    fontweight="bold",
)
plt.tight_layout(rect=[0, 0, 1, 0.96])
save_figure(fig, "Regional_Raw_AAR_Future_4RCP_Panels")

# ============================================================
# 12. EXPORT REGRESSION INPUTS, PROJECTIONS AND TREND STATISTICS
# ============================================================

# Measured regional AAR trend through time.
trend_data = aar.dropna(subset=["Regional_Mean_AAR"]).copy()
trend_data = trend_data[
    trend_data["N_Glaciers"] >= MIN_GLAClERS_PER_YEAR
]

if len(trend_data) >= 3:
    aar_trend = linregress(
        trend_data["YEAR"].to_numpy(),
        trend_data["Regional_Mean_AAR"].to_numpy(),
    )
    trend_stats = {
        "Series": "Measured raw annual regional mean AAR",
        "N": len(trend_data),
        "Slope_AAR_per_year": aar_trend.slope,
        "Slope_AAR_per_decade": aar_trend.slope * 10,
        "Intercept": aar_trend.intercept,
        "r": aar_trend.rvalue,
        "R_squared": aar_trend.rvalue ** 2,
        "p_value": aar_trend.pvalue,
        "Slope_SE": aar_trend.stderr,
    }
else:
    trend_stats = {
        "Series": "Measured raw annual regional mean AAR",
        "N": len(trend_data),
    }

pd.DataFrame([trend_stats]).to_csv(
    OUT_DIR / "Regional_AAR_Linear_Trend_Statistics.csv",
    index=False,
)

# Scenario summary statistics over the projection period.
scenario_summary = []
for rcp in RCP_ORDER:
    series = future[f"{rcp}_Modelled_AAR_Mean"].dropna()
    if series.empty:
        continue

    if len(series) >= 3:
        scenario_trend = linregress(series.index.to_numpy(), series.to_numpy())
        slope_per_decade = scenario_trend.slope * 10
        trend_r2 = scenario_trend.rvalue ** 2
        trend_p = scenario_trend.pvalue
    else:
        slope_per_decade = np.nan
        trend_r2 = np.nan
        trend_p = np.nan

    scenario_summary.append({
        "RCP": rcp,
        "Mean_Projected_AAR_2027_2099": series.mean(),
        "AAR_2027": series.iloc[0],
        "AAR_2099": series.iloc[-1],
        "Change_2027_to_2099": series.iloc[-1] - series.iloc[0],
        "Trend_AAR_per_decade": slope_per_decade,
        "Trend_R_squared": trend_r2,
        "Trend_p_value": trend_p,
        "Mean_5th_Percentile_AAR": future[f"{rcp}_Modelled_AAR_5th"].mean(),
        "Mean_95th_Percentile_AAR": future[f"{rcp}_Modelled_AAR_95th"].mean(),
        "Number_of_BCSD5_Models": len(rcp_groups[rcp]),
    })

pd.DataFrame(scenario_summary).to_csv(
    OUT_DIR / "Regional_AAR_Future_RCP_Summary_Statistics.csv",
    index=False,
)

print("\n=== Future scenario summary ===")
print(pd.DataFrame(scenario_summary).to_string(index=False))

print("\nFinished.")
print("Outputs saved to:", OUT_DIR)
print("Main historical regression figure:",
      OUT_DIR / "Regional_Raw_AAR_Historical_Measured_vs_Modelled.png")
print("Main future projection figure:",
      OUT_DIR / "Regional_Raw_AAR_Historical_and_Future_2027_2099.png")
