"""
Step 4a — Build the ML training table from the digital twin's output.

Target: next-day root zone depletion (mm) — a continuous, smooth
quantity that's much easier to learn than the sparse, spiky
irrigation-event column directly. The irrigation decision itself is
recovered downstream by comparing a predicted depletion to that plot's
RAW threshold, exactly like the digital twin's own trigger logic.

Leakage note: "tomorrow's" weather/NDVI features here use the actual
recorded values for tomorrow (perfect-foresight backtesting) — at real
deployment time these get replaced with forecast values. This is
standard practice for validating the model's dynamics before forecast
uncertainty gets layered on top; called out clearly so it's not
mistaken for real forecast-driven accuracy.

Spatial fold assignment: each row is tagged with its village as a
`cv_fold` column, so Phase 4b can do leave-one-village-out
cross-validation instead of a random split — plots within the same
village are spatially correlated, so a random split would make the
model look more accurate than it really is.

Reads:  data/processed/master_daily.csv
Writes: data/processed/ml_dataset.csv
"""

import numpy as np
import pandas as pd

MASTER_PATH = "data/processed/master_daily.csv"
OUT_PATH = "data/processed/ml_dataset.csv"

STATIC_SOIL_COLS = ["phh2o", "soc", "clay", "sand", "silt", "bdod", "cec", "nitrogen", "theta_fc", "theta_wp"]


def main():
    print("Loading master_daily.csv...")
    df = pd.read_csv(MASTER_PATH, parse_dates=["date"], low_memory=False)
    df = df.sort_values(["plot_id", "date"]).reset_index(drop=True)

    g = df.groupby("plot_id", sort=False)

    # target: next day's depletion
    df["target_depletion_next"] = g["depletion_mm"].shift(-1)

    # "tomorrow's" driving variables (perfect-foresight stand-in for a weather forecast)
    for col in ["etc_mm", "PRECTOTCORR", "kc", "ndvi_filled", "raw_mm", "taw_mm"]:
        df[f"{col}_next"] = g[col].shift(-1)

    # today's state, known at decision time
    df = df.rename(columns={"depletion_mm": "depletion_today"})

    # seasonal encoding for the prediction day (cyclical, so Dec 31 -> Jan 1 is a small step, not a jump)
    next_doy = (df["date"] + pd.Timedelta(days=1)).dt.dayofyear
    df["doy_sin_next"] = np.sin(2 * np.pi * next_doy / 365)
    df["doy_cos_next"] = np.cos(2 * np.pi * next_doy / 365)

    df["cv_fold"] = df["village"]  # leave-one-village-out CV in Phase 4b

    feature_cols = (
        ["depletion_today", "area_ha"]
        + STATIC_SOIL_COLS
        + [f"{c}_next" for c in ["etc_mm", "PRECTOTCORR", "kc", "ndvi_filled", "raw_mm", "taw_mm"]]
        + ["doy_sin_next", "doy_cos_next"]
    )
    keep_cols = ["plot_id", "village", "date", "cv_fold"] + feature_cols + ["target_depletion_next"]

    ml_df = df[keep_cols].copy()

    # drop rows with no next-day target (last day per plot) or any missing feature
    before = len(ml_df)
    ml_df = ml_df.dropna(subset=feature_cols + ["target_depletion_next"])
    after = len(ml_df)
    print(f"Dropped {before - after:,} rows with no next-day target or missing features "
          f"(expected: exactly {df['plot_id'].nunique()} rows, one per plot, for the missing-target case)")

    ml_df.to_csv(OUT_PATH, index=False)
    print(f"\nWrote {OUT_PATH} ({len(ml_df):,} rows, {len(feature_cols)} features)")

    print("\n-- Feature columns --")
    for c in feature_cols:
        print(f"  {c}")

    print("\n-- Target (next-day depletion, mm) summary --")
    print(ml_df["target_depletion_next"].agg(["min", "max", "mean", "std"]).round(2))

    print("\n-- Rows per village (cv_fold) --")
    print(ml_df["cv_fold"].value_counts())


if __name__ == "__main__":
    main()
