# Jefferson Park Glacier: AAR trend + Water-Year temperature model
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
AAR_FILE = BASE_DIR / "AAR_interpolation_extrapolation_19Nov.csv"
PRISM_FILE = BASE_DIR / "PRISM_ppt_tmin_tmean_tmax_Preliminary_800m_197901_202610_44.6841_-121.8070.csv"
OUT_DIR = BASE_DIR / "output_PRISM_modelled_AAR"
OUT_DIR.mkdir(exist_ok=True)

START_YEAR, END_YEAR = 1985, 2026
BASELINE_START, BASELINE_END = 1991, 2020
CLIP_MODELLED_AAR = False  # True only if you want predictions constrained to 0-1

# --- AAR ---
aar = pd.read_csv(AAR_FILE)
aar.columns = aar.columns.str.strip()
year_col = "YEAR" if "YEAR" in aar.columns else "Year"
aar[year_col] = pd.to_numeric(aar[year_col], errors="coerce")
aar["AAR"] = pd.to_numeric(aar["AAR"], errors="coerce")
aar = aar.dropna(subset=[year_col]).copy()
aar["Year"] = aar[year_col].astype(int)
aar = aar[["Year", "AAR"]].drop_duplicates("Year", keep="last")
aar = aar[(aar.Year >= START_YEAR) & (aar.Year <= END_YEAR)].sort_values("Year")

# --- PRISM monthly climate ---
clim = pd.read_csv(PRISM_FILE, skiprows=11)
clim.columns = ["Date", "Precipitation", "Tmin", "Tmean", "Tmax"]
clim["Date"] = pd.to_datetime(clim["Date"], format="%Y-%m", errors="coerce")
for c in ["Precipitation", "Tmin", "Tmean", "Tmax"]:
    clim[c] = pd.to_numeric(clim[c], errors="coerce")
clim = clim.dropna(subset=["Date"])
clim["Year"] = clim.Date.dt.year
clim["Month"] = clim.Date.dt.month
clim["Temperature"] = clim["Tmean"]

# Water year ending year: Oct-Dec assigned to following year
clim["Water_Year"] = clim["Year"]
clim.loc[clim.Month >= 10, "Water_Year"] += 1
wy = clim.groupby("Water_Year").agg(
    WY_Temperature=("Temperature", "mean"),
    Months=("Temperature", "count")
)
wy.loc[wy.Months != 12, "WY_Temperature"] = np.nan
wy.index.name = "Year"

baseline = wy.loc[BASELINE_START:BASELINE_END, "WY_Temperature"].mean()
wy["WY_Temperature_Anomaly"] = wy["WY_Temperature"] - baseline

# --- Match and fit regression ---
data = aar.merge(wy, left_on="Year", right_index=True, how="left")
fitdata = data.dropna(subset=["AAR", "WY_Temperature_Anomaly"]).copy()
if len(fitdata) < 3:
    raise ValueError("Fewer than 3 matched AAR and Water-Year temperature values.")

reg = linregress(fitdata["WY_Temperature_Anomaly"], fitdata["AAR"])
slope, intercept = reg.slope, reg.intercept
data["Modelled_AAR_WY_Temperature"] = slope * data["WY_Temperature_Anomaly"] + intercept
if CLIP_MODELLED_AAR:
    data["Modelled_AAR_WY_Temperature"] = data["Modelled_AAR_WY_Temperature"].clip(0, 1)

n = len(fitdata)
r2 = reg.rvalue**2
print("\n=== AAR vs Water-Year Temperature Anomaly ===")
print(f"N = {n}")
print(f"Model: AAR = {slope:.5f} * WY temperature anomaly + {intercept:.5f}")
print(f"r = {reg.rvalue:.4f}; R² = {r2:.4f}; p = {reg.pvalue:.6g}")
print(f"1991-2020 WY temperature baseline = {baseline:.3f} °C")

# --- Original AAR trend ---
aar_valid = data.dropna(subset=["AAR"])
trend_slope, trend_intercept = np.polyfit(aar_valid["Year"], aar_valid["AAR"], 1)
data["AAR_Trend"] = trend_slope * data["Year"] + trend_intercept
trend_pred = trend_slope * aar_valid["Year"] + trend_intercept
ss_res = np.sum((aar_valid["AAR"] - trend_pred)**2)
ss_tot = np.sum((aar_valid["AAR"] - aar_valid["AAR"].mean())**2)
trend_r2 = 1 - ss_res/ss_tot if ss_tot else np.nan
maxrow = aar_valid.loc[aar_valid["AAR"].idxmax()]
minrow = aar_valid.loc[aar_valid["AAR"].idxmin()]

# Mapped glacier-outline period; update if needed
first_mapped, last_mapped = 1988, 2023

# --- Plot in the original AAR-trend style, adding modelled AAR ---
fig, ax = plt.subplots(figsize=(14, 7))
ax.axhspan(0, .3, color="red", alpha=.20, zorder=0)
ax.axhspan(.6, 1, color="green", alpha=.20, zorder=0)
ax.axhline(.3, color="red", linewidth=1, alpha=.4)
ax.axhline(.6, color="green", linewidth=1, alpha=.4)

# ax.axvspan(START_YEAR, first_mapped, color="lightgray", alpha=.35, zorder=0)
# ax.axvspan(last_mapped, END_YEAR, color="lightgray", alpha=.35, zorder=0)

ax.plot(data.Year, data.AAR, color="black", marker="o", markersize=5,
        linewidth=1.8, label="Measured AAR", zorder=4)

# Dashed bridge over isolated missing AAR years
missing = data.loc[data.AAR.isna(), "Year"].tolist()
bridge_label = True
for yr in missing:
    prev = data.loc[data.Year == yr-1, "AAR"].values
    nxt = data.loc[data.Year == yr+1, "AAR"].values
    if len(prev) and len(nxt) and pd.notna(prev[0]) and pd.notna(nxt[0]):
        ax.plot([yr-1, yr+1], [prev[0], nxt[0]], "r--", lw=1.5,
                label="Missing AAR data" if bridge_label else None, zorder=2)
        bridge_label = False

# ax.plot(data.Year, data.AAR_Trend, color="gray", ls="--", lw=2.5,
#         label=f"Linear AAR trend ({trend_slope:.4f} yr⁻¹)", zorder=2)

model = data.dropna(subset=["Modelled_AAR_WY_Temperature"])
ax.plot(model.Year, model.Modelled_AAR_WY_Temperature, color="#e4921f",
        marker="s", markersize=4, lw=2, label="Modelled AAR (Water-Year temperature)", zorder=3)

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
#ax.text((START_YEAR+first_mapped)/2, .72, "Extrapolation", color="dimgray", fontsize=9, ha="center")
#ax.text((last_mapped+END_YEAR)/2, .72, "Extrapolation", color="dimgray", fontsize=9, ha="center")

stats = (f"Water-Year temperature model\nN = {n}\n"
         f"AAR = {slope:.3f}T + {intercept:.3f}\n"
         f"R² = {r2:.3f}\np = {reg.pvalue:.3g}")
ax.text(.02, .98, stats, transform=ax.transAxes, ha="left", va="top", fontsize=10,
        bbox=dict(boxstyle="round", facecolor="white", edgecolor="gray", alpha=.9))

ax.set_title("Measured vs Modelled AAR, 1985-2026\nJefferson Park Glacier",
             fontsize=15, fontweight="bold")
ax.set_xlabel("Year", fontsize=12, fontweight="bold")
ax.set_ylabel("AAR", fontsize=12, fontweight="bold")
ax.set_xlim(START_YEAR, END_YEAR)
ax.set_ylim(0, 1)
ax.set_xticks(np.arange(START_YEAR, END_YEAR+1, 5))
ax.set_yticks(np.arange(0, 1.01, .2))
ax.grid(True, linestyle="--", alpha=.3)
ax.legend(loc="upper right", fontsize=9, frameon=True)
plt.tight_layout()

figfile = OUT_DIR / "AAR_trend_with_WY_temperature_model.png"
plt.savefig(figfile, dpi=300, bbox_inches="tight")
plt.show()

# Export matched data and modelled values, plus regression stats
data.to_csv(OUT_DIR / "AAR_WY_temperature_modelled.csv", index=False)
pd.DataFrame([{
    "Predictor": "Water_Year_Temperature_Anomaly",
    "N": n, "Slope": slope, "Intercept": intercept,
    "r": reg.rvalue, "R_squared": r2, "p_value": reg.pvalue,
    "Slope_SE": reg.stderr, "WY_baseline_1991_2020_C": baseline,
    "AAR_trend_slope_per_year": trend_slope, "AAR_trend_R_squared": trend_r2
}]).to_csv(OUT_DIR / "WY_temperature_AAR_regression_results.csv", index=False)

print("\nAAR trend statistics:")
print(f"Trend slope = {trend_slope:.5f} per year; R² = {trend_r2:.3f}")
print("\nSaved:")
print(figfile)
print(OUT_DIR / "AAR_WY_temperature_modelled.csv")
print(OUT_DIR / "WY_temperature_AAR_regression_results.csv")
