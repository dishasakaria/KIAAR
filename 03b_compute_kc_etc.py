"""
Step 3b — Turn NDVI into a sugarcane crop coefficient (Kc), then compute
actual crop water use (ETc = ETo x Kc).

How Kc is derived from NDVI:
  A linear NDVI-Kc scaling, standard in remote-sensing-driven irrigation
  literature: bare/dormant ground (low NDVI) gets Kc near the FAO-56
  sugarcane initial-stage value (~0.4); full, healthy canopy (high NDVI)
  gets Kc near the FAO-56 mid-season peak (~1.25). Everything in between
  scales linearly. The NDVI "low" and "high" anchor points are taken
  from YOUR data's actual 5th/95th percentile (not hardcoded), since
  your specific satellite processing and local conditions shift where
  "bare soil" and "full canopy" land in NDVI terms.

Handling NDVI gaps (monsoon cloud cover, flagged in Phase 2c):
  Any plot-month with fewer than 5 valid pixels, or fully missing, is
  first blanked out, then filled per-plot by time interpolation —
  sugarcane canopy changes smoothly over weeks, so interpolating across
  a cloudy month is far more defensible than either leaving a gap or
  trusting a noisy low-pixel-count reading.

Reads / writes: data/processed/master_daily.csv
  Adds columns: ndvi_filled, kc, etc_mm
"""

import pandas as pd

MASTER_PATH = "data/processed/master_daily.csv"
NDVI_COUNT_MIN = 5  # same threshold used for flagging in Phase 2c

KC_MIN = 0.4   # FAO-56 sugarcane initial-stage coefficient
KC_MAX = 1.25  # FAO-56 sugarcane mid-season peak coefficient


def main():
    print("Loading master_daily.csv...")
    df = pd.read_csv(MASTER_PATH, parse_dates=["date"], low_memory=False)
    df = df.sort_values(["plot_id", "date"]).reset_index(drop=True)

    # blank out unreliable NDVI readings (too few clear pixels)
    unreliable = df["ndvi_count"] < NDVI_COUNT_MIN
    df.loc[unreliable, "ndvi_mean"] = pd.NA

    # percentile anchors computed from the still-trustworthy readings only
    trustworthy = df.loc[~unreliable, "ndvi_mean"].dropna()
    ndvi_p5, ndvi_p95 = trustworthy.quantile([0.05, 0.95])
    print(f"NDVI anchors from trustworthy readings: p5={ndvi_p5:.3f}, p95={ndvi_p95:.3f}")

    # fill gaps per plot: interpolate over time, then extend to edges
    # (limit_direction='both' handles gaps at the very start/end of a
    # plot's series, where there's nothing to interpolate between)
    n_missing_before = df["ndvi_mean"].isna().sum()
    df["ndvi_filled"] = df.groupby("plot_id")["ndvi_mean"].transform(
        lambda s: s.interpolate(method="linear", limit_direction="both")
    )
    n_missing_after = df["ndvi_filled"].isna().sum()
    print(
        f"NDVI gaps: {n_missing_before:,} rows unreliable/missing -> "
        f"{n_missing_after:,} still missing after interpolation "
        f"(should be 0 unless a whole plot has no data at all)"
    )

    # NDVI -> Kc, linear scaling clipped to [KC_MIN, KC_MAX]
    frac = ((df["ndvi_filled"] - ndvi_p5) / (ndvi_p95 - ndvi_p5)).clip(0, 1)
    df["kc"] = KC_MIN + frac * (KC_MAX - KC_MIN)

    df["etc_mm"] = df["eto_mm"] * df["kc"]

    df.to_csv(MASTER_PATH, index=False)
    print(f"Wrote kc, etc_mm, ndvi_filled columns back into {MASTER_PATH}")

    print("\n-- Kc sanity check (expect roughly 0.4-1.25 by construction) --")
    print(df["kc"].agg(["min", "max", "mean"]).round(3))

    print("\n-- ETc (crop water use) by month, mm/day --")
    print(df.groupby(df["date"].dt.month)["etc_mm"].mean().round(2))

    print("\n-- Plots with zero NDVI data at all (Kc will be a flat default for these) --")
    fully_missing_plots = df.groupby("plot_id")["ndvi_filled"].apply(lambda s: s.isna().all())
    flagged = fully_missing_plots[fully_missing_plots].index.tolist()
    print(flagged if flagged else "none")


if __name__ == "__main__":
    main()
