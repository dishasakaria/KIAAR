"""
STEP 10 — Crop Growth Health Score for the farmer app card
(Good / Medium / Bad, per plot, updated daily)

METHODOLOGY — built on a published, standard framework, not invented:
  NOAA/FAO's Vegetation Health Index (VHI) is a globally-used composite
  index combining:
    VCI (Vegetation Condition Index) - how the current NDVI compares to
      this location's own historical NDVI range (separates "naturally
      sparse crop" from "actually stressed crop")
    TCI (Temperature Condition Index) - how current canopy temperature
      compares to this location's own historical temperature range
      (hotter than usual = more heat/water stress)
    VHI = 0.5 * VCI + 0.5 * TCI  (standard NOAA/FAO weighting)
  Published, widely-used thresholds: VHI < 40 = vegetation stress,
  VHI > 60 = favorable condition. Source: NOAA STAR Global Vegetation
  Health Products; FAO Agricultural Stress Index System (ASIS).

EXTENSION beyond the standard satellite-only VHI: this project already
computes two more direct water-stress signals the standard VHI doesn't
use — CWSI (from Landsat thermal, Step 8) and root-zone depletion
fraction (from the FAO-56 digital twin, Step 3d). Blending a soil-
water-balance signal into a vegetation health index is a well-precedented
extension in irrigation-specific crop monitoring literature (e.g. VCI/TCI
+ soil moisture combinations for agricultural, as opposed to purely
meteorological, drought monitoring). This project's version:

  Growth_Health_Score = 0.35*VCI + 0.25*TCI + 0.20*(100 - CWSI*100)
                         + 0.20*(100 - depletion_fraction*100)

  depletion_fraction = depletion_mm / raw_mm (how close the plot is to
  its irrigation trigger point right now - 0 = just irrigated, 1 = at
  the trigger threshold)

  Weights are a documented starting point (VCI/TCI kept at the combined
  0.5 the published VHI uses, split 35/25 instead of 25/25 to lean
  slightly toward vegetation signal, with the two soil/thermal-stress
  terms added at 20% each) - NOT independently validated for sugarcane
  specifically. This should be treated as a v1 formula to be tuned once
  real farmer feedback or sensor ground-truth exists (see the retraining
  note below), not a final validated weighting.

CLASSIFICATION (same published thresholds as standard VHI):
  Score >= 60  -> "Good"
  40 <= Score < 60 -> "Medium"
  Score < 40   -> "Bad"

ON "REAL-TIME" AND "RETRAINING" — setting accurate expectations:
  Not all inputs update at the same speed, and the app card should
  reflect that honestly rather than imply false precision:
    - Weather-driven values (GDD, depletion, CWSI's air-temp term)
      -> update daily, driven by Open-Meteo/ERA5-Land or NASA POWER
    - Satellite NDVI/LST -> limited by real satellite revisit + cloud
      cover, NOT truly daily. This script uses the most recent
      available cloud-free reading within a rolling window (default
      16 days) rather than waiting for a full calendar month, which
      is more "real-time-feeling" than the monthly composite used
      elsewhere in this pipeline, but still not literally daily.
    - Soil properties (SoilGrids/OpenLandMap) -> essentially static;
      re-pulling more than once every few months has no value.
  "Retraining" is a different concept from "updating the score":
    - The SCORE recalculates daily as new weather/depletion data
      arrives (this script).
    - RETRAINING (adjusting the formula's weights, or eventually
      replacing this hand-built formula with a trained ML model) only
      makes sense once real labeled outcomes exist to train against -
      e.g. a farmer confirming "yes this plot was actually stressed,"
      or real yield outcomes at harvest. Retraining daily before any
      such ground-truth exists would just be re-fitting to noise.
      Recommended cadence once ground-truth starts arriving: monthly
      or seasonal retraining, not continuous.

Reads:  data/processed/master_daily.csv (needs cwsi, ndvi_filled,
        depletion_mm, raw_mm, T2M columns - i.e. run through Step 8
        first)
Writes: data/processed/growth_health_scores.csv (latest score per plot,
        what the farmer app card would read)
"""

import pandas as pd

MASTER_PATH = "data/processed/master_daily.csv"
OUT_PATH = "data/processed/growth_health_scores.csv"

VCI_WEIGHT = 0.35
TCI_WEIGHT = 0.25
CWSI_WEIGHT = 0.20
DEPLETION_WEIGHT = 0.20


def compute_vci(df: pd.DataFrame) -> pd.Series:
    # per-plot historical NDVI range (this project's own data as the
    # baseline, since it doesn't yet have decades of history the way
    # NOAA's global VHI product does)
    grp = df.groupby("plot_id")["ndvi_filled"]
    ndvi_min = grp.transform("min")
    ndvi_max = grp.transform("max")
    denom = (ndvi_max - ndvi_min).replace(0, pd.NA)
    vci = ((df["ndvi_filled"] - ndvi_min) / denom * 100).clip(0, 100)
    return vci.fillna(50)  # neutral score if a plot has no NDVI range yet


def compute_tci(df: pd.DataFrame) -> pd.Series:
    # per-plot historical canopy temperature range (uses LST where
    # available, falls back to air temp for rows with no LST reading)
    temp_col = df["lst_filled_c"].fillna(df["T2M"])
    grp = temp_col.groupby(df["plot_id"])
    t_min = grp.transform("min")
    t_max = grp.transform("max")
    denom = (t_max - t_min).replace(0, pd.NA)
    tci = ((t_max - temp_col) / denom * 100).clip(0, 100)  # hotter = lower TCI
    return tci.fillna(50)


def classify(score):
    if pd.isna(score):
        return "UNKNOWN"
    if score >= 60:
        return "Good"
    if score >= 40:
        return "Medium"
    return "Bad"


def main():
    print("Loading master_daily.csv...")
    df = pd.read_csv(MASTER_PATH, parse_dates=["date"], low_memory=False)

    required = ["ndvi_filled", "cwsi", "depletion_mm", "raw_mm", "T2M"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing columns: {missing}. Run Steps 3, 7, and 8 first.")

    df["vci"] = compute_vci(df)
    df["tci"] = compute_tci(df)

    depletion_fraction = (df["depletion_mm"] / df["raw_mm"]).clip(0, 1)
    cwsi_component = (1 - df["cwsi"].fillna(0)) * 100
    depletion_component = (1 - depletion_fraction.fillna(0)) * 100

    df["growth_health_score"] = (
        VCI_WEIGHT * df["vci"]
        + TCI_WEIGHT * df["tci"]
        + CWSI_WEIGHT * cwsi_component
        + DEPLETION_WEIGHT * depletion_component
    )
    df["growth_health_status"] = df["growth_health_score"].apply(classify)

    latest = df.sort_values("date").groupby("plot_id").tail(1)
    out = latest[[
        "plot_id", "village", "date", "growth_stage" if "growth_stage" in latest.columns else "plot_id",
        "growth_health_score", "growth_health_status", "vci", "tci", "cwsi", "depletion_mm", "raw_mm",
    ]].copy()
    out["growth_health_score"] = out["growth_health_score"].round(1)
    out = out.sort_values(["village", "plot_id"]).reset_index(drop=True)

    out.to_csv(OUT_PATH, index=False)
    print(f"Wrote {OUT_PATH} ({len(out)} rows — one per plot, this is the app card feed)")

    print("\n-- Status distribution (what the farmer app cards would show right now) --")
    print(out["growth_health_status"].value_counts())

    print("\n-- Score sanity check (0-100 by construction) --")
    print(out["growth_health_score"].agg(["min", "max", "mean"]).round(1))


if __name__ == "__main__":
    main()
