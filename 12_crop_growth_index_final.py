"""
STEP 12 — Final Crop Growth Index (Good / Medium / Bad), incorporating
every data source now in the pipeline. This SUPERSEDES Step 10's score
(same idea, now with soil moisture and canopy density added, and using
OpenLandMap's directly-measured FC/WP where available instead of the
Saxton-Rawls estimate).

FORMULA — an extension of NOAA/FAO's published Vegetation Health Index
(VHI = 0.5*VCI + 0.5*TCI), incorporating this project's own additional
signals that a satellite-only VHI doesn't have access to:

  Crop_Growth_Index =
      0.25 * VCI                     (greenness vs this plot's own history)
    + 0.20 * TCI                     (canopy temp vs this plot's own history)
    + 0.15 * LCI                     (leaf area vs this plot's own history - NEW)
    + 0.15 * SMCI                    (SAR soil moisture vs this plot's own history - NEW)
    + 0.15 * (100 - CWSI*100)        (thermal water-stress index, inverted)
    + 0.10 * (100 - depletion_frac*100)  (FAO-56 water balance depletion, inverted)

  VCI, TCI, LCI, SMCI all follow the same NOAA-style normalization:
  (current - this plot's historical min) / (this plot's historical max
  - min) * 100 - meaning EVERY plot calibrates against its own history
  automatically, with no manual training step and no labeled data
  required. This is what makes the score self-updating: as new daily
  data arrives, each plot's min/max range refreshes, and today's score
  is computed relative to that refreshed range.

  Weights are a v1 starting point (same honest caveat as Step 10) -
  document them as such, not as a validated result. Once real
  ground-truth exists (farmer feedback, yield outcomes, or physical
  sensor readings once KIAAR installs them), these hand-set weights
  should be replaced by a supervised model trained against that
  ground-truth - see the note at the bottom of this file for how that
  transition would work.

CLASSIFICATION: >=60 Good, 40-59 Medium, <40 Bad (same NOAA/FAO
published thresholds used throughout this project).

Reads:  data/processed/master_daily.csv (needs Steps 3/7/8 already run)
        data/processed/openlandmap_soil.csv
        data/processed/sentinel1_soil_moisture_monthly.csv
        data/processed/sentinel2_lai_monthly.csv
Writes: data/processed/master_daily.csv (adds new columns)
        data/processed/crop_growth_index_80plots.csv (the final app-card feed)
"""

import pandas as pd

MASTER_PATH = "data/processed/master_daily.csv"
OLM_PATH = "data/processed/openlandmap_soil.csv"
S1_PATH = "data/processed/sentinel1_soil_moisture_monthly.csv"
LAI_PATH = "data/processed/sentinel2_lai_monthly.csv"
OUT_PATH = "data/processed/crop_growth_index_80plots.csv"

WEIGHTS = {"vci": 0.25, "tci": 0.20, "lci": 0.15, "smci": 0.15, "cwsi": 0.15, "depletion": 0.10}


def normalize_to_own_history(series: pd.Series, plot_id: pd.Series, invert: bool = False) -> pd.Series:
    grp = series.groupby(plot_id)
    lo = grp.transform("min")
    hi = grp.transform("max")
    denom = (hi - lo).replace(0, pd.NA)
    val = (series - lo) / denom
    if invert:
        val = 1 - val
    return (val.clip(0, 1) * 100).fillna(50)


def main():
    print("Loading master_daily.csv and new data sources...")
    df = pd.read_csv(MASTER_PATH, parse_dates=["date"], low_memory=False)

    # merge OpenLandMap (static) - use directly-measured FC/WP where available,
    # falling back to the existing Saxton-Rawls estimate if the merge is missing
    try:
        olm = pd.read_csv(OLM_PATH)
        df = df.merge(olm, on="plot_id", how="left")
        df["theta_fc"] = (df["olm_fc_33kpa"] / 100).fillna(df.get("theta_fc"))
        df["theta_wp"] = (df["olm_wp_1500kpa"] / 100).fillna(df.get("theta_wp"))
        print("Merged OpenLandMap soil - using directly-measured FC/WP where available.")
    except FileNotFoundError:
        print(f"WARNING: {OLM_PATH} not found - run Step 11 first. Continuing with existing theta_fc/theta_wp.")

    # merge Sentinel-1 (monthly)
    try:
        s1 = pd.read_csv(S1_PATH)
        df["_year"], df["_month"] = df["date"].dt.year, df["date"].dt.month
        df = df.merge(s1.rename(columns={"year": "_year", "month": "_month"}),
                       on=["plot_id", "_year", "_month"], how="left")
        df = df.drop(columns=["_year", "_month"])
        df = df.sort_values(["plot_id", "date"])
        df["vv_filled"] = df.groupby("plot_id")["vv_backscatter_db"].transform(
            lambda s: s.interpolate(limit_direction="both"))
        print("Merged Sentinel-1 SAR soil moisture proxy.")
    except FileNotFoundError:
        print(f"WARNING: {S1_PATH} not found - run Step 11 first. SMCI will default to neutral (50).")
        df["vv_filled"] = pd.NA

    # merge Sentinel-2 LAI (monthly)
    try:
        lai = pd.read_csv(LAI_PATH)
        df["_year"], df["_month"] = df["date"].dt.year, df["date"].dt.month
        df = df.merge(lai.rename(columns={"year": "_year", "month": "_month"}),
                       on=["plot_id", "_year", "_month"], how="left")
        df = df.drop(columns=["_year", "_month"])
        df = df.sort_values(["plot_id", "date"])
        df["lai_filled"] = df.groupby("plot_id")["lai_mean"].transform(
            lambda s: s.interpolate(limit_direction="both"))
        print("Merged Sentinel-2 LAI.")
    except FileNotFoundError:
        print(f"WARNING: {LAI_PATH} not found - run Step 11 first. LCI will default to neutral (50).")
        df["lai_filled"] = pd.NA

    required = ["ndvi_filled", "cwsi", "lst_filled_c", "depletion_mm", "raw_mm", "T2M"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing columns: {missing}. Run Steps 3, 7, and 8 first.")

    df["vci"] = normalize_to_own_history(df["ndvi_filled"], df["plot_id"])
    temp_for_tci = df["lst_filled_c"].fillna(df["T2M"])
    df["tci"] = normalize_to_own_history(temp_for_tci, df["plot_id"], invert=True)  # hotter = lower TCI
    df["lci"] = normalize_to_own_history(df["lai_filled"], df["plot_id"])
    # higher backscatter ~ wetter soil, so no inversion needed for "higher = better" direction
    df["smci"] = normalize_to_own_history(df["vv_filled"], df["plot_id"])

    depletion_fraction = (df["depletion_mm"] / df["raw_mm"]).clip(0, 1).fillna(0)
    cwsi_component = (1 - df["cwsi"].fillna(0)) * 100
    depletion_component = (1 - depletion_fraction) * 100

    df["crop_growth_index"] = (
        WEIGHTS["vci"] * df["vci"] + WEIGHTS["tci"] * df["tci"]
        + WEIGHTS["lci"] * df["lci"] + WEIGHTS["smci"] * df["smci"]
        + WEIGHTS["cwsi"] * cwsi_component + WEIGHTS["depletion"] * depletion_component
    )

    def classify(score):
        if pd.isna(score):
            return "UNKNOWN"
        return "Good" if score >= 60 else ("Medium" if score >= 40 else "Bad")

    df["crop_growth_status"] = df["crop_growth_index"].apply(classify)

    df.to_csv(MASTER_PATH, index=False)

    latest = df.sort_values("date").groupby("plot_id").tail(1)
    cols = ["plot_id", "village", "date", "crop_growth_index", "crop_growth_status",
            "vci", "tci", "lci", "smci", "cwsi"]
    out = latest[[c for c in cols if c in latest.columns]].copy()
    out["crop_growth_index"] = out["crop_growth_index"].round(1)
    out = out.sort_values(["village", "plot_id"]).reset_index(drop=True)
    out.to_csv(OUT_PATH, index=False)

    print(f"\nWrote {OUT_PATH} ({len(out)} rows — the final app-card feed)")
    print("\n-- Status distribution --")
    print(out["crop_growth_status"].value_counts())
    print("\n-- Score sanity check (0-100 by construction) --")
    print(out["crop_growth_index"].agg(["min", "max", "mean"]).round(1))


if __name__ == "__main__":
    main()
