# Jefferson Park Glacier: BCSD5 Water-Year Temperature -> AAR model
# Combines the historical AAR-temperature model with BCSD5 projections.
# Uses the BCSD5 ensemble mean for historical calibration and RCP-specific
# ensemble means for future projections.

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress

# ============================================================
# 1. FILE PATHS / SETTINGS
# ============================================================
BASE_DIR = Path(__file__).resolve().parent
AAR_FILE = BASE_DIR / "AAR_interpolation_extrapolation_19Nov.csv"
TAS_FILE = BASE_DIR / "LLNL_downscaled_RCPs_Jeff_Park_Glacier" / "bcsd5" / "tas.csv"
PROJECTION_FILE = BASE_DIR / "LLNL_downscaled_RCPs_Jeff_Park_Glacier" / "bcsd5" / "Projections5.txt"
PRISM_FILE = BASE_DIR / "PRISM_ppt_tmin_tmean_tmax_Preliminary_800m_197901_202610_44.6841_-121.8070.csv"

OUT_DIR = BASE_DIR / "output_BCSD5_modelled_AAR"
OUT_DIR.mkdir(exist_ok=True)

AAR_START, AAR_END = 1985, 2026
BASELINE_START, BASELINE_END = 1991, 2020
FUTURE_START, FUTURE_END = 2027, 2099
CLIP_MODELLED_AAR = False  # Keep False to show unconstrained linear predictions

# ============================================================
# 2. READ AAR
# ============================================================
aar = pd.read_csv(AAR_FILE)
aar.columns = aar.columns.str.strip()
year_col = "YEAR" if "YEAR" in aar.columns else "Year"
aar[year_col] = pd.to_numeric(aar[year_col], errors="coerce")
aar["AAR"] = pd.to_numeric(aar["AAR"], errors="coerce")
aar = aar.dropna(subset=[year_col]).copy()
aar["Year"] = aar[year_col].astype(int)
aar = aar[["Year", "AAR"]].drop_duplicates("Year", keep="last")
aar = aar[(aar.Year >= AAR_START) & (aar.Year <= AAR_END)].sort_values("Year")

# ============================================================
# 3. READ BCSD5 TAS AND PROJECTION NAMES
# ============================================================
tas = pd.read_csv(TAS_FILE, header=None)
tas = tas.rename(columns={0: "Year", 1: "Month"})
tas["Year"] = pd.to_numeric(tas["Year"], errors="coerce").astype(int)
tas["Month"] = pd.to_numeric(tas["Month"], errors="coerce").astype(int)
temperature_columns = tas.columns[2:]

with open(PROJECTION_FILE, "r") as f:
    projection_names = [
        line.strip().split("#")[0].strip()
        for line in f if line.strip()
    ]

if len(projection_names) != len(temperature_columns):
    raise ValueError("Projection-name count does not match tas.csv temperature columns.")

tas.columns = ["Year", "Month"] + projection_names
tas[projection_names] = tas[projection_names].apply(pd.to_numeric, errors="coerce")

# Water Year ending year: Oct-Dec assigned to following year
tas["Water_Year"] = np.where(tas["Month"] >= 10, tas["Year"] + 1, tas["Year"])

wya = tas.groupby("Water_Year")[projection_names].mean()
month_count = tas.groupby("Water_Year")["Month"].count()
wya = wya.loc[month_count == 12]

# ============================================================
# 4. CALIBRATE EACH BCSD5 MODEL TO PRISM 1991-2020 BASELINE
# ============================================================
prism = pd.read_csv(PRISM_FILE, skiprows=10)
prism["Date"] = pd.to_datetime(prism["Date"], format="%Y-%m", errors="coerce")
prism["tmean (degrees C)"] = pd.to_numeric(prism["tmean (degrees C)"], errors="coerce")
prism = prism.dropna(subset=["Date"])
prism["Year"] = prism["Date"].dt.year
prism["Month"] = prism["Date"].dt.month
prism["Water_Year"] = np.where(prism["Month"] >= 10, prism["Year"] + 1, prism["Year"])
prism_wya = prism.groupby("Water_Year")["tmean (degrees C)"].mean()
prism_month_count = prism.groupby("Water_Year")["Month"].count()
prism_wya = prism_wya.loc[prism_month_count == 12]

prism_baseline = prism_wya.loc[BASELINE_START:BASELINE_END].mean()
bcsd5_baseline = wya.loc[BASELINE_START:BASELINE_END].mean()
bcsd5_bias = bcsd5_baseline - prism_baseline
wya_calibrated = wya.subtract(bcsd5_bias, axis="columns")
wya_calibrated_anomaly = wya_calibrated - prism_baseline

print(f"PRISM WY temperature baseline ({BASELINE_START}-{BASELINE_END}): {prism_baseline:.3f} °C")
print("BCSD5 calibrated baseline mean:", 
      wya_calibrated.loc[BASELINE_START:BASELINE_END].mean().mean())

# ============================================================
# 5. BCSD5 ENSEMBLE MEAN / RCP GROUPS
# ============================================================
bcsd5_ensemble_mean = wya_calibrated_anomaly.mean(axis=1)
bcsd5_ensemble_5th = wya_calibrated_anomaly.quantile(0.05, axis=1)
bcsd5_ensemble_95th = wya_calibrated_anomaly.quantile(0.95, axis=1)

rcp_groups = {
    "RCP 2.6": [], "RCP 4.5": [], "RCP 6.0": [], "RCP 8.5": []
}
for projection in projection_names:
    name = projection.lower()
    if name.endswith("rcp26") or "rcp26" in name:
        rcp_groups["RCP 2.6"].append(projection)
    elif name.endswith("rcp45") or "rcp45" in name:
        rcp_groups["RCP 4.5"].append(projection)
    elif name.endswith("rcp60") or "rcp60" in name:
        rcp_groups["RCP 6.0"].append(projection)
    elif name.endswith("rcp85") or "rcp85" in name:
        rcp_groups["RCP 8.5"].append(projection)

rcp_order = ["RCP 2.6", "RCP 4.5", "RCP 6.0", "RCP 8.5"]
rcp_colors = {
    "RCP 2.6": "#0072B2",  # blue
    "RCP 4.5": "#E69F00",  # orange
    "RCP 6.0": "#009E73",  # green
    "RCP 8.5": "#D55E00",  # vermilion
}
rcp_mean = {}
rcp_5th = {}
rcp_95th = {}
for rcp, models in rcp_groups.items():
    if not models:
        print(f"WARNING: No projections detected for {rcp}")
        continue
    rcp_mean[rcp] = wya_calibrated_anomaly[models].mean(axis=1)
    rcp_5th[rcp] = wya_calibrated_anomaly[models].quantile(0.05, axis=1)
    rcp_95th[rcp] = wya_calibrated_anomaly[models].quantile(0.95, axis=1)
    print(f"{rcp}: {len(models)} models")

# Save temperature inputs used
wya_calibrated_anomaly.to_csv(OUT_DIR / "BCSD5_calibrated_WY_temperature_anomaly_all_models.csv")
pd.DataFrame({rcp: series for rcp, series in rcp_mean.items()}).to_csv(
    OUT_DIR / "BCSD5_RCP_ensemble_mean_temperature_anomaly.csv")

# ============================================================
# 6. HISTORICAL REGRESSION: MEASURED AAR vs BCSD5 ENSEMBLE MEAN
# ============================================================
historical_temp = bcsd5_ensemble_mean.loc[AAR_START:AAR_END]
data = aar.merge(historical_temp.rename("BCSD5_Ensemble_Mean_WY_Temperature_Anomaly"),
                 left_on="Year", right_index=True, how="left")
fitdata = data.dropna(subset=["AAR", "BCSD5_Ensemble_Mean_WY_Temperature_Anomaly"]).copy()
if len(fitdata) < 3:
    raise ValueError("Too few overlapping AAR and BCSD5 historical temperature years.")

reg = linregress(fitdata["BCSD5_Ensemble_Mean_WY_Temperature_Anomaly"], fitdata["AAR"])
slope, intercept = reg.slope, reg.intercept
r2 = reg.rvalue**2
data["Modelled_AAR_BCSD5"] = slope * data["BCSD5_Ensemble_Mean_WY_Temperature_Anomaly"] + intercept
if CLIP_MODELLED_AAR:
    data["Modelled_AAR_BCSD5"] = data["Modelled_AAR_BCSD5"].clip(0, 1)

n = len(fitdata)
residuals = fitdata["AAR"] - (slope * fitdata["BCSD5_Ensemble_Mean_WY_Temperature_Anomaly"] + intercept)
rmse = np.sqrt(np.mean(residuals**2))
bias = np.mean((slope * fitdata["BCSD5_Ensemble_Mean_WY_Temperature_Anomaly"] + intercept) - fitdata["AAR"])

print("\\n=== AAR vs BCSD5 ensemble-mean WY temperature anomaly ===")
print(f"N = {n}")
print(f"AAR = {slope:.5f} * Temperature anomaly + {intercept:.5f}")
print(f"r = {reg.rvalue:.4f}; R² = {r2:.4f}; p = {reg.pvalue:.6g}")
print(f"RMSE = {rmse:.4f}; Bias = {bias:.4f}")

# ============================================================
# 7. FUTURE MODELLED AAR: APPLY HISTORICAL COEFFICIENTS
# ============================================================
future_years = np.arange(FUTURE_START, FUTURE_END + 1)
future = pd.DataFrame(index=future_years)
future.index.name = "Year"

for rcp in rcp_order:
    if rcp not in rcp_mean:
        continue
    temp_series = rcp_mean[rcp].loc[FUTURE_START:FUTURE_END]
    future[f"{rcp}_Temperature_Anomaly"] = temp_series
    future[f"{rcp}_Modelled_AAR"] = slope * temp_series + intercept
    future[f"{rcp}_AAR_5th_TempSpread"] = slope * rcp_5th[rcp].loc[FUTURE_START:FUTURE_END] + intercept
    future[f"{rcp}_AAR_95th_TempSpread"] = slope * rcp_95th[rcp].loc[FUTURE_START:FUTURE_END] + intercept

if CLIP_MODELLED_AAR:
    for c in future.columns:
        if "Modelled_AAR" in c or "AAR_5th" in c or "AAR_95th" in c:
            future[c] = future[c].clip(0, 1)

# Historical predictions based on ensemble mean temperature
historical_predictions = pd.DataFrame({
    "Year": bcsd5_ensemble_mean.loc[AAR_START:AAR_END].index,
    "BCSD5_Ensemble_Mean_Temperature_Anomaly": bcsd5_ensemble_mean.loc[AAR_START:AAR_END].values
})
historical_predictions["Modelled_AAR"] = (
    slope * historical_predictions["BCSD5_Ensemble_Mean_Temperature_Anomaly"] + intercept
)
if CLIP_MODELLED_AAR:
    historical_predictions["Modelled_AAR"] = historical_predictions["Modelled_AAR"].clip(0, 1)

# ============================================================
# 7B. LINEAR TRENDS: MEASURED AND MODELLED AAR vs YEAR
# ============================================================
measured_trend_data = data.dropna(subset=["AAR"])
measured_trend = linregress(measured_trend_data["Year"], measured_trend_data["AAR"])

# modelled_trend_data = historical_predictions.dropna(subset=["Modelled_AAR"])
# modelled_trend = linregress(modelled_trend_data["Year"], modelled_trend_data["Modelled_AAR"])

print("\\n=== Linear trends in AAR through time ===")
print(f"Measured AAR: {measured_trend.slope*10:+.4f} AAR/decade; "
      f"R²={measured_trend.rvalue**2:.4f}; p={measured_trend.pvalue:.6g}; N={len(measured_trend_data)}")
# print(f"Modelled AAR: {modelled_trend.slope*10:+.4f} AAR/decade; "
#       f"R²={modelled_trend.rvalue**2:.4f}; p={modelled_trend.pvalue:.6g}; N={len(modelled_trend_data)}")

# ============================================================
# 8. PLOT HISTORICAL AAR: MEASURED vs BCSD5-MODELLED
# ============================================================
aar_valid = data.dropna(subset=["AAR"])
maxrow = aar_valid.loc[aar_valid["AAR"].idxmax()]
minrow = aar_valid.loc[aar_valid["AAR"].idxmin()]

fig, ax = plt.subplots(figsize=(14, 7))
ax.axhspan(0, .3, color="red", alpha=.20, zorder=0)
ax.axhspan(.6, 1, color="green", alpha=.20, zorder=0)
ax.axhline(.3, color="red", linewidth=1, alpha=.4)
ax.axhline(.6, color="green", linewidth=1, alpha=.4)

ax.plot(data.Year, data.AAR, color="black", marker="o", markersize=5,
        linewidth=1.8, label="Measured AAR", zorder=4)
# Bridge isolated missing AAR values
missing = data.loc[data.AAR.isna(), "Year"].tolist()
bridge_label = True
for yr in missing:
    prev = data.loc[data.Year == yr-1, "AAR"].values
    nxt = data.loc[data.Year == yr+1, "AAR"].values
    if len(prev) and len(nxt) and pd.notna(prev[0]) and pd.notna(nxt[0]):
        ax.plot([yr-1, yr+1], [prev[0], nxt[0]], "r--", lw=1.5,
                label="Missing AAR data" if bridge_label else None, zorder=2)
        bridge_label = False

model_hist = data.dropna(subset=["Modelled_AAR_BCSD5"])
ax.plot(model_hist.Year, model_hist.Modelled_AAR_BCSD5, color="#e4921f",
        marker="s", markersize=4, lw=2,
        label="Modelled AAR (BCSD5 ensemble mean)", zorder=3)

# Linear trend lines
xtrend = np.array([AAR_START, AAR_END])
ax.plot(xtrend, measured_trend.intercept + measured_trend.slope*xtrend,
        color="black", linestyle=":", linewidth=2,
        label=f"Measured trend ({measured_trend.slope*10:+.3f}/decade)")
# ax.plot(xtrend, modelled_trend.intercept + modelled_trend.slope*xtrend,
#         color="#e4921f", linestyle=":", linewidth=2,
#         label=f"Modelled trend ({modelled_trend.slope*10:+.3f}/decade)")

ax.scatter(maxrow.Year, maxrow.AAR, color="green", s=100, zorder=6)
ax.annotate(f"Max AAR ({int(maxrow.Year)}, {maxrow.AAR:.2f})",
            xy=(maxrow.Year, maxrow.AAR), xytext=(maxrow.Year+1, maxrow.AAR+.10),
            arrowprops=dict(arrowstyle="->", color="gray"), fontsize=11, fontweight="bold")
ax.scatter(minrow.Year, minrow.AAR, color="red", s=100, zorder=6)
ax.annotate(f"Min AAR ({int(minrow.Year)}, {minrow.AAR:.2f})",
            xy=(minrow.Year, minrow.AAR), xytext=(2025, .08),
            arrowprops=dict(arrowstyle="->", color="gray"), fontsize=11, fontweight="bold", ha="right")

ax.text(1986, .91, "AAR > 0.6", color="darkgreen", fontsize=12, fontweight="bold")
ax.text(1986, .05, "AAR < 0.3", color="darkred", fontsize=12, fontweight="bold")

stats = (f"Temperature-AAR regression\nN = {n}\n"
         f"AAR = {slope:.3f}T + {intercept:.3f}\n"
         f"R² = {r2:.3f}; p = {reg.pvalue:.3g}\nRMSE = {rmse:.3f}\n\n"
         f"Measured AAR linear trend\n"
         f"{measured_trend.slope*10:+.3f} AAR/decade\n"
         f"p = {measured_trend.pvalue:.3g}")
ax.text(.02, .98, stats, transform=ax.transAxes, ha="left", va="top", fontsize=10,
        bbox=dict(boxstyle="round", facecolor="white", edgecolor="gray", alpha=.9))
ax.set_title(f"Measured vs Modelled AAR, {AAR_START}-{AAR_END}\nJefferson Park Glacier",
             fontsize=15, fontweight="bold")
ax.set_xlabel("Year", fontsize=12, fontweight="bold")
ax.set_ylabel("AAR", fontsize=12, fontweight="bold")
ax.set_xlim(AAR_START, AAR_END)
ax.set_ylim(0, 1)
ax.set_xticks(np.arange(AAR_START, AAR_END+1, 5))
ax.set_yticks(np.arange(0, 1.01, .2))
ax.grid(True, linestyle="--", alpha=.3)
ax.legend(loc="upper right", fontsize=9, frameon=True)
plt.tight_layout()
hist_fig = OUT_DIR / "Measured_vs_BCSD5_Modelled_AAR_Historical.png"
plt.savefig(hist_fig, dpi=300, bbox_inches="tight")
plt.show()

# ============================================================
# 9. PLOT HISTORICAL + FUTURE MODELLED AAR (FOUR RCP SCENARIOS)
# ============================================================
fig, ax = plt.subplots(figsize=(15, 7))

# Threshold-zone shading: solid fills in the historical period,
# light hatching (no solid fill) in the future projection period.
ax.fill_between([AAR_START, FUTURE_START], 0, .3,
                color="red", alpha=.12, zorder=0)
ax.fill_between([AAR_START, FUTURE_START], .6, 1,
                color="green", alpha=.12, zorder=0)

ax.fill_between([FUTURE_START, FUTURE_END], 0, .3,
                facecolor="none", edgecolor="red", hatch="///",
                linewidth=0, alpha=.35, zorder=0)
ax.fill_between([FUTURE_START, FUTURE_END], .6, 1,
                facecolor="none", edgecolor="green", hatch="///",
                linewidth=0, alpha=.35, zorder=0)

ax.axhline(.3, color="red", linewidth=1, alpha=.4)
ax.axhline(.6, color="green", linewidth=1, alpha=.4)

# Observed AAR
ax.plot(data.Year, data.AAR, color="black", marker="o", markersize=4,
        linewidth=1.7, label="Measured AAR", zorder=4)
# Historical model based on BCSD5 ensemble mean
ax.plot(historical_predictions.Year, historical_predictions.Modelled_AAR,
        color="#e4921f", linewidth=2, linestyle="--",
        label="Modelled AAR (historical BCSD5 ensemble mean)", zorder=3)

# Linear trend lines across the historical period
ax.plot(xtrend, measured_trend.intercept + measured_trend.slope*xtrend,
        color="black", linestyle=":", linewidth=1.8,
        label=f"Measured trend ({measured_trend.slope*10:+.3f}/decade)")
# ax.plot(xtrend, modelled_trend.intercept + modelled_trend.slope*xtrend,
#         color="#e4921f", linestyle=":", linewidth=1.8,
#         label=f"Modelled trend ({modelled_trend.slope*10:+.3f}/decade)")

# Future RCP model lines; shading shows temperature-model ensemble spread
for rcp in rcp_order:
    if rcp not in rcp_mean:
        continue
    y = future[f"{rcp}_Modelled_AAR"]
    lo = future[f"{rcp}_AAR_5th_TempSpread"]
    hi = future[f"{rcp}_AAR_95th_TempSpread"]
    ax.plot(future.index, y, color=rcp_colors[rcp], linewidth=2.2, label=f"{rcp} modelled AAR")
    # Sort lower/upper in case the regression slope is negative
    lower = np.minimum(lo, hi)
    upper = np.maximum(lo, hi)
    ax.fill_between(future.index, lower, upper, color=rcp_colors[rcp], alpha=.13, linewidth=0)

ax.axvline(FUTURE_START, color="gray", linestyle=":", linewidth=1.5)
ax.text(FUTURE_START+1, .97, "Future projections", color="dimgray", fontsize=10, va="top")
ax.text(1986, .91, "AAR > 0.6", color="darkgreen", fontsize=11, fontweight="bold")
ax.text(1986, .05, "AAR < 0.3", color="darkred", fontsize=11, fontweight="bold")

stats2 = (f"Temperature-AAR calibration ({AAR_START}-{AAR_END})\n"
          f"N = {n}; R² = {r2:.3f}; p = {reg.pvalue:.3g}\nRMSE = {rmse:.3f}\n\n"
          f"Measured AAR linear trend\n"
          f"{measured_trend.slope*10:+.3f} AAR/decade\n"
          f"p = {measured_trend.pvalue:.3g}")
ax.text(.02, .98, stats2, transform=ax.transAxes, ha="left", va="top", fontsize=10,
        bbox=dict(boxstyle="round", facecolor="white", edgecolor="gray", alpha=.9))

ax.set_title("Historical and Projected Modelled AAR, Jefferson Park Glacier",
             fontsize=15, fontweight="bold")
ax.set_xlabel("Year", fontsize=12, fontweight="bold")
ax.set_ylabel("AAR", fontsize=12, fontweight="bold")
ax.set_xlim(AAR_START, FUTURE_END)
ax.set_ylim(0, 1)
ax.set_xticks(np.arange(1990, FUTURE_END+1, 10))
ax.set_yticks(np.arange(0, 1.01, .2))
ax.grid(True, linestyle="--", alpha=.3)
ax.legend(loc="upper right", fontsize=9, frameon=True, ncol=2)
plt.tight_layout()
future_fig = OUT_DIR / "Historical_and_Future_BCSD5_Modelled_AAR_2027-2099.png"
plt.savefig(future_fig, dpi=300, bbox_inches="tight")
plt.show()

# ============================================================
# 10. EXPORT DATA AND MODEL STATISTICS
# ============================================================
data.to_csv(OUT_DIR / "AAR_Historical_BCSD5_Modelled.csv", index=False)
historical_predictions.to_csv(OUT_DIR / "BCSD5_Historical_Modelled_AAR_EnsembleMean.csv", index=False)
future.to_csv(OUT_DIR / "BCSD5_Future_Modelled_AAR_by_RCP.csv")

pd.DataFrame([{
    "Predictor": "BCSD5 calibrated ensemble-mean WY temperature anomaly",
    "N": n, "Slope": slope, "Intercept": intercept,
    "r": reg.rvalue, "R_squared": r2, "p_value": reg.pvalue,
    "Slope_SE": reg.stderr, "RMSE": rmse, "Bias_Model_minus_Measured": bias,
    "PRISM_1991_2020_WY_baseline_C": prism_baseline,
    "Calibration_period_start": AAR_START,
    "Calibration_period_end": AAR_END
}]).to_csv(OUT_DIR / "BCSD5_WY_Temperature_AAR_Regression_Statistics.csv", index=False)

pd.DataFrame([
    {
        "Series": "Measured AAR",
        "N": len(measured_trend_data),
        "Slope_AAR_per_year": measured_trend.slope,
        "Slope_AAR_per_decade": measured_trend.slope * 10,
        "Intercept": measured_trend.intercept,
        "r": measured_trend.rvalue,
        "R_squared": measured_trend.rvalue**2,
        "p_value": measured_trend.pvalue,
        "Slope_SE": measured_trend.stderr,
    },
    # {
    #     "Series": "Modelled AAR (BCSD5 all-model ensemble mean)",
    #     "N": len(modelled_trend_data),
    #     "Slope_AAR_per_year": modelled_trend.slope,
    #     "Slope_AAR_per_decade": modelled_trend.slope * 10,
    #     "Intercept": modelled_trend.intercept,
    #     "r": modelled_trend.rvalue,
    #     "R_squared": modelled_trend.rvalue**2,
    #     "p_value": modelled_trend.pvalue,
    #     "Slope_SE": modelled_trend.stderr,
    # },
]).to_csv(OUT_DIR / "AAR_Linear_Trend_Regression_Statistics.csv", index=False)

print("\\nFinished. Outputs saved to:", OUT_DIR)
print("Historical figure:", hist_fig)
print("Historical + future figure:", future_fig)
