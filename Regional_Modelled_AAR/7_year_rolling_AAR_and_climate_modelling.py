# ============================================================
# Regional glacier AAR modelling using 7-year rolling mean AAR and temperature
#
# Method:
# 1. Calculate the equal-weighted annual regional mean AAR from five glaciers.
# 2. Calculate a 7-year centred rolling mean of regional AAR.
#    A window needs at least 4 valid annual regional means.
# 3. Calculate annual BCSD5 WY temperature anomalies for all models.
# 4. Calculate the RCP/all-model ensemble mean first, then apply a
#    7-year centred rolling average to the ensemble-mean temperature.
# 5. Regress historical 7-year rolling regional AAR against 7-year
#    rolling BCSD5 ensemble-mean WY temperature anomaly.
# 6. Apply the regression to annual temperature from each BCSD5 model
#    in each RCP. The regression output represents the smoothed AAR response;
#    do NOT apply a second rolling average to the predicted AAR.
# 7. Export figures, processed data, regression statistics and projections.
#
# IMPORTANT:
# - Both regional AAR and ensemble-mean temperature are 7-year centred
#   rolling means. Temperature ensemble averaging is done BEFORE rolling.
# - The regression relates 7-year rolling AAR to 7-year rolling
#   ensemble-mean WY temperature anomaly.
# - Adjacent rolling AAR values overlap and are temporally autocorrelated.
#   Interpret conventional OLS p-values cautiously.
# - The 5th-95th percentile envelope represents BCSD5 model spread only.
# - Linear predictions can fall outside the physical AAR range [0, 1].
#   CLIP_MODELLED_AAR is False by default so this is visible.
# ============================================================

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import linregress

# ============================================================
# 1. FILE PATHS / SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

AAR_FILE = BASE_DIR / "all_AAR.csv"

BCSD5_DIR = BASE_DIR / "bcsd5_regional" / "bcsd5"
TAS_FILE = BCSD5_DIR / "tas_SpatialStat_mean.csv"
PROJECTION_NAMES_FILE = BCSD5_DIR / "COLS_SpatialStat.txt"

OUT_DIR = BASE_DIR / "output_rolling_AAR_and_Regional_BCSD5"
OUT_DIR.mkdir(parents=True, exist_ok=True)

AAR_START = 1985
AAR_END = 2026
FUTURE_START = 2027
FUTURE_END = 2099

BASELINE_START = 1991
BASELINE_END = 2020

ROLLING_WINDOW = 7
ROLLING_MIN_PERIODS = 4
MIN_GLAClERS_PER_YEAR = 3

CLIP_MODELLED_AAR = False
SAVE_MODEL_LEVEL_FUTURE = True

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
    names = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            cleaned = line.split("#")[0].strip()
            if cleaned:
                names.append(cleaned.split()[0])
    return names


def identify_rcp(model_name):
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
    """October-September mean; Oct-Dec assigned to the following WY."""
    df = monthly_df.copy()
    df["Water_Year"] = np.where(
        df["Month"] >= 10, df["Year"] + 1, df["Year"]
    )

    grouped = df.groupby("Water_Year")
    wy_mean = grouped[value_columns].mean()
    month_count = grouped["Month"].nunique()

    complete_years = month_count[month_count == 12].index
    wy_mean = wy_mean.loc[wy_mean.index.isin(complete_years)].sort_index()
    wy_mean.index = wy_mean.index.astype(int)
    wy_mean.index.name = "Year"
    return wy_mean


def regression_statistics(x, y, regression):
    y_pred = regression.slope * x + regression.intercept
    residuals = y - y_pred
    return {
        "N": int(len(x)),
        "Slope_AAR_per_degC": float(regression.slope),
        "Intercept": float(regression.intercept),
        "r": float(regression.rvalue),
        "R_squared": float(regression.rvalue ** 2),
        "p_value": float(regression.pvalue),
        "Slope_SE": float(regression.stderr),
        "Intercept_SE": float(regression.intercept_stderr),
        "RMSE_AAR": float(np.sqrt(np.mean(residuals ** 2))),
        "Bias_Model_minus_Observed_AAR": float(np.mean(y_pred - y)),
    }


def save_figure(fig, stem):
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def rolling_mean(series):
    """7-year centred rolling mean; at least 4 valid annual values."""
    return series.rolling(
        window=ROLLING_WINDOW,
        center=True,
        min_periods=ROLLING_MIN_PERIODS
    ).mean()


# ============================================================
# 3. READ AAR AND CALCULATE ANNUAL REGIONAL MEAN
# ============================================================

if not AAR_FILE.exists():
    raise FileNotFoundError(f"AAR file not found: {AAR_FILE}")

aar = pd.read_csv(AAR_FILE)
aar.columns = aar.columns.astype(str).str.strip()

if "YEAR" not in aar.columns:
    raise KeyError(f"'YEAR' column not found. Columns: {aar.columns.tolist()}")

required_aar_columns = list(GLACIER_COLUMNS.values())
missing = [c for c in required_aar_columns if c not in aar.columns]
if missing:
    raise KeyError("Missing AAR columns: " + ", ".join(missing))

aar["YEAR"] = pd.to_numeric(aar["YEAR"], errors="coerce")
for col in required_aar_columns:
    aar[col] = pd.to_numeric(aar[col], errors="coerce")

aar = aar.dropna(subset=["YEAR"]).copy()
aar["YEAR"] = aar["YEAR"].astype(int)
aar = aar.sort_values("YEAR").drop_duplicates("YEAR", keep="last")
aar = aar[(aar["YEAR"] >= AAR_START) & (aar["YEAR"] <= AAR_END)].copy()

# Equal-weighted mean of the glaciers with valid data in each year.
aar["Regional_Mean_AAR"] = aar[required_aar_columns].mean(axis=1, skipna=True)
aar["Regional_SD_AAR"] = aar[required_aar_columns].std(axis=1, skipna=True, ddof=1)
aar["N_Glaciers"] = aar[required_aar_columns].count(axis=1)

# Only use annual regional means supported by at least the specified
# number of glaciers when calculating the rolling series.
aar["Regional_Mean_AAR_for_Rolling"] = aar["Regional_Mean_AAR"].where(
    aar["N_Glaciers"] >= MIN_GLAClERS_PER_YEAR
)

# Reindex to continuous annual years so rolling windows are truly 7 calendar years.
annual_index = pd.Index(
    np.arange(AAR_START, AAR_END + 1), name="YEAR"
)
aar = aar.set_index("YEAR").reindex(annual_index)
aar.index.name = "YEAR"

aar["Regional_AAR_7yr"] = rolling_mean(
    aar["Regional_Mean_AAR_for_Rolling"]
)

aar.reset_index().to_csv(
    OUT_DIR / "Regional_AAR_Annual_and_7yr_Rolling.csv", index=False
)

print("\n=== Regional AAR ===")
print(f"Annual period: {AAR_START}-{AAR_END}")
print(f"Rolling window: {ROLLING_WINDOW}-year centred mean")
print(f"Minimum valid annual values per window: {ROLLING_MIN_PERIODS}")
print("Annual glacier coverage:")
print(aar["N_Glaciers"].value_counts(dropna=False).sort_index().to_string())
print(
    "Years with valid 7-year rolling AAR:",
    int(aar["Regional_AAR_7yr"].notna().sum())
)


# ============================================================
# 4. READ BCSD5 MONTHLY TEMPERATURE
# ============================================================

for path in [TAS_FILE, PROJECTION_NAMES_FILE]:
    if not path.exists():
        raise FileNotFoundError(f"Required BCSD5 file not found: {path}")

tas_raw = pd.read_csv(TAS_FILE, header=None)
if tas_raw.shape[1] < 3:
    raise ValueError("tas_SpatialStat_mean.csv needs Year, Month and model columns.")

projection_names = read_projection_names(PROJECTION_NAMES_FILE)
if len(projection_names) != tas_raw.shape[1] - 2:
    raise ValueError(
        f"Projection-name count ({len(projection_names)}) does not match "
        f"temperature columns ({tas_raw.shape[1] - 2})."
    )

tas = tas_raw.rename(columns={0: "Year", 1: "Month"}).copy()
tas["Year"] = pd.to_numeric(tas["Year"], errors="coerce")
tas["Month"] = pd.to_numeric(tas["Month"], errors="coerce")
tas = tas.dropna(subset=["Year", "Month"]).copy()
tas["Year"] = tas["Year"].astype(int)
tas["Month"] = tas["Month"].astype(int)

if not tas["Month"].between(1, 12).all():
    raise ValueError("Month column contains values outside 1-12.")

tas.columns = ["Year", "Month"] + projection_names
tas[projection_names] = tas[projection_names].apply(pd.to_numeric, errors="coerce")

print("\n=== Regional BCSD5 dataset ===")
print(f"Monthly rows: {len(tas)}")
print(f"Number of model columns: {len(projection_names)}")

wya = calculate_water_year(tas, projection_names)

rcp_groups = {rcp: [] for rcp in RCP_ORDER}
unidentified = []
for model in projection_names:
    rcp = identify_rcp(model)
    if rcp is None:
        unidentified.append(model)
    else:
        rcp_groups[rcp].append(model)

if unidentified:
    warnings.warn(
        f"{len(unidentified)} model columns could not be assigned to an RCP."
    )

for rcp in RCP_ORDER:
    print(f"{rcp}: {len(rcp_groups[rcp])} models")
    if not rcp_groups[rcp]:
        raise ValueError(f"No models identified for {rcp}; check COLS_SpatialStat.txt.")


# ============================================================
# 5. TEMPERATURE ANOMALIES, ENSEMBLE MEANS, THEN 7-YEAR ROLLING
# ============================================================

baseline_data = wya.loc[BASELINE_START:BASELINE_END]
if baseline_data.empty:
    raise ValueError("No complete Water Years in the 1991-2020 baseline.")

all_model_baseline = np.nanmean(
    baseline_data[projection_names].to_numpy(dtype=float)
)
wya_anomaly = wya - all_model_baseline

# Historical: first calculate the all-model ensemble mean at annual
# resolution, then apply the 7-year centred rolling mean.
historical_ensemble_mean_annual = wya_anomaly[projection_names].mean(axis=1)
historical_ensemble_mean_7yr = rolling_mean(historical_ensemble_mean_annual)

# Future: calculate each RCP's annual ensemble mean first, then roll it.
rcp_temperature_mean_annual = {}
rcp_temperature_mean_7yr = {}
rcp_temperature_5th_7yr = {}
rcp_temperature_95th_7yr = {}

# Retain model-level rolling temperatures to estimate the climate-model
# spread around each RCP ensemble-mean projection.
rcp_model_temperature_7yr = {}

for rcp, models in rcp_groups.items():
    annual_model_temps = wya_anomaly[models].copy()

    # Required sequence: annual RCP ensemble mean -> 7-year rolling mean.
    rcp_mean_annual = annual_model_temps.mean(axis=1)
    rcp_mean_7yr = rolling_mean(rcp_mean_annual)

    rcp_temperature_mean_annual[rcp] = rcp_mean_annual
    rcp_temperature_mean_7yr[rcp] = rcp_mean_7yr

    # For the 5th-95th percentile spread, smooth each model's own annual
    # series, then calculate the cross-model percentiles at each year.
    model_temp_7yr = annual_model_temps.apply(rolling_mean, axis=0)
    rcp_model_temperature_7yr[rcp] = model_temp_7yr
    rcp_temperature_5th_7yr[rcp] = model_temp_7yr.quantile(0.05, axis=1)
    rcp_temperature_95th_7yr[rcp] = model_temp_7yr.quantile(0.95, axis=1)

# Save annual and rolling temperature inputs separately.
wya_anomaly.to_csv(
    OUT_DIR / "Regional_BCSD5_WY_Temperature_Anomaly_All_Models_Annual.csv"
)
pd.DataFrame({
    rcp: rcp_temperature_mean_annual[rcp] for rcp in RCP_ORDER
}).to_csv(OUT_DIR / "Regional_BCSD5_WY_Temperature_Anomaly_RCP_Means_Annual.csv")

pd.DataFrame({
    rcp: rcp_temperature_mean_7yr[rcp] for rcp in RCP_ORDER
}).to_csv(OUT_DIR / "Regional_BCSD5_WY_Temperature_Anomaly_RCP_Means_7yr.csv")

print("\n=== Temperature baseline ===")
print(
    f"All-model BCSD5 WY baseline ({BASELINE_START}-{BASELINE_END}): "
    f"{all_model_baseline:.3f} °C"
)
print("Temperature processing: annual ensemble mean first, then 7-year centred rolling mean.")

# ============================================================
# 6. HISTORICAL REGRESSION: 7-YEAR AAR VS 7-YEAR TEMPERATURE
# ============================================================

historical = pd.DataFrame({
    "YEAR": aar.index,
    "Regional_Mean_AAR": aar["Regional_Mean_AAR"].to_numpy(),
    "N_Glaciers": aar["N_Glaciers"].to_numpy(),
    "Regional_AAR_7yr": aar["Regional_AAR_7yr"].to_numpy(),
})
historical["BCSD5_Ensemble_Mean_WY_Temperature_Anomaly_7yr"] = (
    historical["YEAR"].map(historical_ensemble_mean_7yr)
)

fitdata = historical.dropna(
    subset=[
        "Regional_AAR_7yr",
        "BCSD5_Ensemble_Mean_WY_Temperature_Anomaly_7yr"
    ]
).copy()

if len(fitdata) < 3:
    raise ValueError(
        f"Only {len(fitdata)} overlapping rolling-AAR years available for regression."
    )

x = fitdata["BCSD5_Ensemble_Mean_WY_Temperature_Anomaly_7yr"].to_numpy(dtype=float)
y = fitdata["Regional_AAR_7yr"].to_numpy(dtype=float)

reg = linregress(x, y)
slope = reg.slope
intercept = reg.intercept
stats = regression_statistics(x, y, reg)

# Fitted values represent the smoothed AAR response.
historical["Modelled_Regional_AAR_7yr"] = (
    slope * historical["BCSD5_Ensemble_Mean_WY_Temperature_Anomaly_7yr"] + intercept
)

if CLIP_MODELLED_AAR:
    historical["Modelled_Regional_AAR_7yr"] = (
        historical["Modelled_Regional_AAR_7yr"].clip(0, 1)
    )

stats.update({
    "Predictor": "7-year rolling BCSD5 all-model ensemble-mean WY temperature anomaly",
    "AAR_Response": "7-year centred rolling equal-weighted regional mean AAR",
    "Temperature_Rolling_Window_Years": ROLLING_WINDOW,
    "Rolling_Window_Years": ROLLING_WINDOW,
    "Rolling_Minimum_Valid_Years": ROLLING_MIN_PERIODS,
    "Calibration_Start_Year": int(fitdata["YEAR"].min()),
    "Calibration_End_Year": int(fitdata["YEAR"].max()),
    "Temperature_Baseline_Start": BASELINE_START,
    "Temperature_Baseline_End": BASELINE_END,
    "BCSD5_Temperature_Baseline_C": all_model_baseline,
    "Clip_AAR_0_1": CLIP_MODELLED_AAR,
})

pd.DataFrame([stats]).to_csv(
    OUT_DIR / "Regional_AAR_7yr_AAR_Temp_7yr_Regression_Statistics.csv",
    index=False,
)
historical.to_csv(
    OUT_DIR / "Regional_AAR_7yr_AAR_Temp_7yr_Historical_Measured_and_Modelled.csv",
    index=False,
)
fitdata.to_csv(
    OUT_DIR / "Regional_AAR_7yr_AAR_Temp_7yr_Historical_Regression_Input.csv",
    index=False,
)

print("\n=== 7-year regional AAR vs 7-year BCSD5 temperature ===")
print(f"Regression years: {fitdata['YEAR'].min()}-{fitdata['YEAR'].max()}")
print(f"N = {stats['N']}")
print(f"AAR_7yr = {slope:.6f} * Temperature_7yr anomaly + {intercept:.6f}")
print(f"r = {reg.rvalue:.4f}")
print(f"R² = {reg.rvalue ** 2:.4f}")
print(f"p = {reg.pvalue:.6g}")
print(f"RMSE = {stats['RMSE_AAR']:.4f}")
print("Note: overlapping rolling windows in both variables mean conventional OLS p-values require caution.")


# ============================================================
# 7. FUTURE PROJECTIONS: RCP ENSEMBLE MEAN THEN 7-YEAR TEMPERATURE
# ============================================================

future_years = np.arange(FUTURE_START, FUTURE_END + 1)
future = pd.DataFrame(index=future_years)
future.index.name = "Year"

future_modelled_by_rcp = {}

for rcp in RCP_ORDER:
    models = rcp_groups[rcp]

    # Central projection: apply regression to the RCP ensemble-mean
    # temperature AFTER its 7-year rolling average.
    temp_mean_7yr = rcp_temperature_mean_7yr[rcp].reindex(future_years)
    projected_mean_aar_7yr = slope * temp_mean_7yr + intercept

    # Model spread: apply the same calibrated regression to each model's
    # 7-year rolling temperature series, then calculate 5th/95th percentiles.
    temp_models_7yr = rcp_model_temperature_7yr[rcp].reindex(future_years)
    aar_models_7yr = slope * temp_models_7yr + intercept

    if CLIP_MODELLED_AAR:
        projected_mean_aar_7yr = projected_mean_aar_7yr.clip(0, 1)
        aar_models_7yr = aar_models_7yr.clip(0, 1)

    future_modelled_by_rcp[rcp] = aar_models_7yr

    future[f"{rcp}_Temperature_7yr_Mean"] = temp_mean_7yr
    future[f"{rcp}_Temperature_7yr_5th"] = rcp_temperature_5th_7yr[rcp].reindex(future_years)
    future[f"{rcp}_Temperature_7yr_95th"] = rcp_temperature_95th_7yr[rcp].reindex(future_years)

    # Central line follows the regression applied to the ensemble mean.
    future[f"{rcp}_Modelled_AAR_7yr_Mean"] = projected_mean_aar_7yr

    # Envelope represents model spread after each model's temperature
    # has been 7-year smoothed and transformed through the regression.
    future[f"{rcp}_Modelled_AAR_7yr_5th"] = aar_models_7yr.quantile(0.05, axis=1)
    future[f"{rcp}_Modelled_AAR_7yr_95th"] = aar_models_7yr.quantile(0.95, axis=1)

if SAVE_MODEL_LEVEL_FUTURE:
    frames = []
    for rcp, model_df in future_modelled_by_rcp.items():
        long_df = (
            model_df.rename_axis("Year")
            .reset_index()
            .melt(id_vars="Year", var_name="Model", value_name="Projected_AAR_7yr")
        )
        long_df["RCP"] = rcp
        frames.append(long_df)

    pd.concat(frames, ignore_index=True).to_csv(
        OUT_DIR / "Regional_AAR_7yr_Temp_7yr_Future_Model_Level_Projections.csv",
        index=False,
    )

future.to_csv(OUT_DIR / "Regional_AAR_7yr_AAR_Temp_7yr_Future_Projections_2027_2099.csv")


# ============================================================
# 8. PLOT 1 — INDIVIDUAL AND REGIONAL 7-YEAR ROLLING AAR
# ============================================================

fig, ax = plt.subplots(figsize=(15, 7))
ax.axhspan(0.6, 1.0, color="green", alpha=0.10, zorder=0)
ax.axhspan(0.0, 0.3, color="red", alpha=0.10, zorder=0)
ax.axhline(0.6, color="green", linewidth=1, alpha=0.5)
ax.axhline(0.3, color="red", linewidth=1, alpha=0.5)

for glacier, col in GLACIER_COLUMNS.items():
    glacier_series = aar[col].where(aar["N_Glaciers"] >= MIN_GLAClERS_PER_YEAR)
    glacier_rolling = rolling_mean(glacier_series)
    ax.plot(
        glacier_rolling.index, glacier_rolling,
        color=GLACIER_COLORS[glacier], linewidth=1.5,
        label=f"{glacier} (7-year mean)", alpha=0.85
    )

ax.plot(
    aar.index, aar["Regional_AAR_7yr"],
    color="black", linewidth=2.8,
    label="Regional mean AAR (7-year rolling)", zorder=5
)

ax.set_title("Regional Glacier AAR (7-year Centred Rolling Mean)", fontsize=16, fontweight="bold")
ax.set_xlabel("Year", fontsize=12, fontweight="bold")
ax.set_ylabel("AAR", fontsize=12, fontweight="bold")
ax.set_xlim(AAR_START, AAR_END)
ax.set_ylim(0, 1)
ax.grid(True, linestyle="--", alpha=0.3)
ax.legend(loc="best", fontsize=9, frameon=True, ncol=2)
save_figure(fig, "Regional_AAR_7yr_AAR_Temp_7yr_Rolling_Comparison")


# ============================================================
# 9. PLOT 2 — HISTORICAL MEASURED VS MODELLED 7-YEAR AAR
# ============================================================

fig, ax = plt.subplots(figsize=(14, 7))
ax.axhspan(0.6, 1.0, color="green", alpha=0.10, zorder=0)
ax.axhspan(0.0, 0.3, color="red", alpha=0.10, zorder=0)
ax.axhline(0.6, color="green", linewidth=1, alpha=0.5)
ax.axhline(0.3, color="red", linewidth=1, alpha=0.5)

ax.plot(
    historical["YEAR"], historical["Regional_AAR_7yr"],
    color="black", marker="o", markersize=3.5, linewidth=1.8,
    label="Measured regional AAR (7-year rolling)"
)
ax.plot(
    historical["YEAR"], historical["Modelled_Regional_AAR_7yr"],
    color="#e4921f", linestyle="--", linewidth=2.2,
    label="Regression modelled AAR response"
)

stats_text = (
    "7-year AAR vs 7-year temperature regression\n"
    f"r = {reg.rvalue:.3f}; R² = {reg.rvalue ** 2:.3f}\n"
    f"p = {reg.pvalue:.3g}\n"
    f"RMSE = {stats['RMSE_AAR']:.3f}\n"
    f"N = {stats['N']}\n"
    f"Window = {ROLLING_WINDOW} years"
)
ax.text(
    0.02, 0.98, stats_text, transform=ax.transAxes,
    ha="left", va="top", fontsize=10,
    bbox=dict(boxstyle="round", facecolor="white", edgecolor="grey", alpha=0.9)
)

ax.set_title("Measured vs Modelled Regional AAR (7-year Rolling Model)", fontsize=15, fontweight="bold")
ax.set_xlabel("Year", fontsize=12, fontweight="bold")
ax.set_ylabel("Regional mean AAR", fontsize=12, fontweight="bold")
ax.set_xlim(AAR_START, AAR_END)
ax.set_ylim(0, 1)
ax.grid(True, linestyle="--", alpha=0.3)
ax.legend(loc="best", fontsize=9, frameon=True)
save_figure(fig, "Regional_AAR_7yr_AAR_Temp_7yr_Historical_Measured_vs_Modelled")


# ============================================================
# 10. PLOT 3 — HISTORICAL AND FUTURE 7-YEAR AAR RESPONSE
# ============================================================

fig, ax = plt.subplots(figsize=(16, 8))
# Historical background: solid transparent shading
historical_xmax = (
    (FUTURE_START - AAR_START) /
    (FUTURE_END - AAR_START)
)

ax.axhspan(
    0.0, 0.3,
    xmin=0, xmax=historical_xmax,
    facecolor="red", alpha=0.10, zorder=0
)

ax.axhspan(
    0.6, 1.0,
    xmin=0, xmax=historical_xmax,
    facecolor="green", alpha=0.10, zorder=0
)

# Future background: hatched shading
ax.axhspan(
    0.0, 0.3,
    xmin=historical_xmax, xmax=1,
    facecolor="none",
    edgecolor="red",
    hatch="///",
    linewidth=0,
    alpha=0.45,
    zorder=0
)

ax.axhspan(
    0.6, 1.0,
    xmin=historical_xmax, xmax=1,
    facecolor="none",
    edgecolor="green",
    hatch="///",
    linewidth=0,
    alpha=0.45,
    zorder=0
)
ax.axhline(0.3, color="red", linewidth=1, alpha=0.5)
ax.axhline(0.6, color="green", linewidth=1, alpha=0.5)

ax.plot(
    historical["YEAR"], historical["Regional_AAR_7yr"],
    color="black", marker="o", markersize=3, linewidth=1.6,
    label="Measured regional AAR (7-year rolling)", zorder=4
)
ax.plot(
    historical["YEAR"], historical["Modelled_Regional_AAR_7yr"],
    color="#e4921f", linestyle="--", linewidth=2,
    label="Historical modelled 7-year AAR", zorder=3
)

for rcp in RCP_ORDER:
    mean = future[f"{rcp}_Modelled_AAR_7yr_Mean"]
    lo = future[f"{rcp}_Modelled_AAR_7yr_5th"]
    hi = future[f"{rcp}_Modelled_AAR_7yr_95th"]

    ax.plot(
        future.index, mean, color=RCP_COLORS[rcp], linewidth=2.2,
        label=f"{rcp} modelled 7-year AAR", zorder=4
    )
    ax.fill_between(
        future.index, np.minimum(lo, hi), np.maximum(lo, hi),
        color=RCP_COLORS[rcp], alpha=0.12, linewidth=0, zorder=2
    )

ax.axvline(FUTURE_START, color="grey", linestyle=":", linewidth=1.5)
ax.text(FUTURE_START + 1, 0.97, "Future projections", color="dimgray", fontsize=10, va="top")

stats_text = (
    "Historical regression\n"
    f"R² = {reg.rvalue ** 2:.3f}; p = {reg.pvalue:.3g}\n"
    f"RMSE = {stats['RMSE_AAR']:.3f}\n"
    f"N = {stats['N']}\n\n"
    "Shading: 5th-95th percentile BCSD5 model spread"
)
ax.text(
    0.02, 0.98, stats_text, transform=ax.transAxes,
    ha="left", va="top", fontsize=9.5,
    bbox=dict(boxstyle="round", facecolor="white", edgecolor="grey", alpha=0.9)
)

ax.set_title("Historical and Projected Regional AAR (7-year Rolling AAR and Temperature Model)", fontsize=16, fontweight="bold")
ax.set_xlabel("Year", fontsize=13, fontweight="bold")
ax.set_ylabel("Regional mean AAR (7-year rolling)", fontsize=13, fontweight="bold")
ax.set_xlim(AAR_START, FUTURE_END)
ax.set_ylim(0, 1)
ax.set_xticks(np.arange(1990, FUTURE_END + 1, 10))
ax.grid(True, linestyle="--", alpha=0.3)
ax.legend(loc="upper right", fontsize=9, frameon=True, ncol=2)
save_figure(fig, "Regional_AAR_7yr_AAR_Temp_7yr_Historical_and_Future_2027_2099")


# ============================================================
# 11. PLOT 4 — FOUR-PANEL FUTURE RCP PROJECTIONS
# ============================================================

fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharex=True, sharey=True)
axes = axes.flatten()

for ax, rcp in zip(axes, RCP_ORDER):
    mean = future[f"{rcp}_Modelled_AAR_7yr_Mean"]
    lo = future[f"{rcp}_Modelled_AAR_7yr_5th"]
    hi = future[f"{rcp}_Modelled_AAR_7yr_95th"]

    ax.axhspan(0.0, 0.3, color="red", alpha=0.10, zorder=0)
    ax.axhspan(0.6, 1.0, color="green", alpha=0.10, zorder=0)
    ax.axhline(0.3, color="red", linewidth=1, alpha=0.5)
    ax.axhline(0.6, color="green", linewidth=1, alpha=0.5)

    ax.plot(
        future.index, mean, color=RCP_COLORS[rcp], linewidth=2.2,
        label=f"{rcp} ensemble mean"
    )
    ax.fill_between(
        future.index, np.minimum(lo, hi), np.maximum(lo, hi),
        color=RCP_COLORS[rcp], alpha=0.18,
        label="5th-95th percentile model spread"
    )

    ax.set_title(rcp, fontsize=13, fontweight="bold")
    ax.set_xlim(FUTURE_START, FUTURE_END)
    ax.set_ylim(0, 1)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="best", fontsize=8, frameon=True)

for ax in axes[2:]:
    ax.set_xlabel("Year", fontsize=11, fontweight="bold")
for ax in axes[::2]:
    ax.set_ylabel("Regional mean AAR (7-year rolling)", fontsize=10, fontweight="bold")

fig.suptitle("Regional Future 7-year AAR Projection by RCP (7-year Temperature, 2027-2099)", fontsize=16, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.96])
save_figure(fig, "Regional_AAR_7yr_AAR_Temp_7yr_Future_4RCP_Panels")


# ============================================================
# 12. EXPORT TREND AND SCENARIO SUMMARY STATISTICS
# ============================================================

trend_data = historical.dropna(subset=["Regional_AAR_7yr"]).copy()
if len(trend_data) >= 3:
    measured_trend = linregress(
        trend_data["YEAR"].to_numpy(),
        trend_data["Regional_AAR_7yr"].to_numpy()
    )
    measured_trend_stats = {
        "Series": "Measured 7-year rolling regional AAR",
        "N": len(trend_data),
        "Slope_AAR_per_year": measured_trend.slope,
        "Slope_AAR_per_decade": measured_trend.slope * 10,
        "r": measured_trend.rvalue,
        "R_squared": measured_trend.rvalue ** 2,
        "p_value": measured_trend.pvalue,
    }
else:
    measured_trend_stats = {"Series": "Measured 7-year rolling regional AAR", "N": len(trend_data)}

pd.DataFrame([measured_trend_stats]).to_csv(
    OUT_DIR / "Regional_AAR_7yr_AAR_Temp_7yr_Linear_Trend_Statistics.csv", index=False
)

scenario_summary = []
for rcp in RCP_ORDER:
    series = future[f"{rcp}_Modelled_AAR_7yr_Mean"].dropna()
    if series.empty:
        continue

    if len(series) >= 3:
        trend = linregress(series.index.to_numpy(), series.to_numpy())
        slope_per_decade = trend.slope * 10
        trend_r2 = trend.rvalue ** 2
        trend_p = trend.pvalue
    else:
        slope_per_decade = np.nan
        trend_r2 = np.nan
        trend_p = np.nan

    scenario_summary.append({
        "RCP": rcp,
        "Mean_Projected_AAR_7yr": series.mean(),
        "AAR_7yr_2027": series.iloc[0],
        "AAR_7yr_2099": series.iloc[-1],
        "Change_2027_to_2099": series.iloc[-1] - series.iloc[0],
        "Trend_AAR_per_decade": slope_per_decade,
        "Trend_R_squared": trend_r2,
        "Trend_p_value_descriptive_only": trend_p,
        "Mean_5th_Percentile_AAR": future[f"{rcp}_Modelled_AAR_7yr_5th"].mean(),
        "Mean_95th_Percentile_AAR": future[f"{rcp}_Modelled_AAR_7yr_95th"].mean(),
        "Number_of_BCSD5_Models": len(rcp_groups[rcp]),
    })

summary_df = pd.DataFrame(scenario_summary)
summary_df.to_csv(
    OUT_DIR / "Regional_AAR_7yr_AAR_Temp_7yr_Future_RCP_Summary_Statistics.csv",
    index=False
)

print("\n=== Future 7-year AAR scenario summary ===")
print(summary_df.to_string(index=False))

print("\nFinished.")
print("Outputs saved to:", OUT_DIR)
print("Main historical figure:",
      OUT_DIR / "Regional_AAR_7yr_AAR_Temp_7yr_Historical_Measured_vs_Modelled.png")
print("Main future figure:",
      OUT_DIR / "Regional_AAR_7yr_AAR_Temp_7yr_Historical_and_Future_2027_2099.png")
