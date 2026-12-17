"""
Step 2c — Merge weather + soil + satellite into one master daily dataset,
with sanity checks before we build anything on top of it.

Joins:
  - weather_daily.csv   -> joined by village + date (one weather series
                           per village, same value for every plot in it)
  - soil_properties.csv -> joined by plot_id (static, same value every row
                           for that plot)
  - ndvi_ndwi_monthly.csv -> joined by plot_id + year + month (the same
                           monthly satellite value is used for every day
                           within that month — this is deliberately coarse;
                           Phase 3 only needs monthly-resolution Kc anyway)

Output:
  data/processed/master_daily.csv — one row per plot per day
  Printed sanity checks — read these before moving to Phase 3.
"""

import geopandas as gpd
import pandas as pd

PLOTS_PATH = "data/processed/plots_master.gpkg"
WEATHER_PATH = "data/processed/weather_daily.csv"
SOIL_PATH = "data/processed/soil_properties.csv"
NDVI_PATH = "data/processed/ndvi_ndwi_monthly.csv"
OUT_PATH = "data/processed/master_daily.csv"

NDVI_COUNT_WARN_THRESHOLD = 5  # fewer valid 10m pixels than this = treat NDVI as unreliable


def load_inputs():
    plots = gpd.read_file(PLOTS_PATH).drop(columns="geometry")
    weather = pd.read_csv(WEATHER_PATH, parse_dates=["date"])
    soil = pd.read_csv(SOIL_PATH)
    ndvi = pd.read_csv(NDVI_PATH)
    return plots, weather, soil, ndvi


def merge_all(plots, weather, soil, ndvi):
    weather["year"] = weather["date"].dt.year
    weather["month"] = weather["date"].dt.month

    # every plot gets its village's daily weather
    df = plots.merge(weather, on="village", how="left")

    # static soil properties, one row per plot, repeated across all its dates
    df = df.merge(soil, on="plot_id", how="left")

    # monthly NDVI/NDWI broadcast across the days in that month
    df = df.merge(ndvi, on=["plot_id", "year", "month"], how="left")

    return df


def sanity_check(df: pd.DataFrame):
    print("=== Sanity checks ===")
    print(f"Total rows: {len(df):,}")
    print(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")
    print(f"Distinct plots: {df['plot_id'].nunique()} (expect 80)")

    print("\n-- Missing values per column (top offenders) --")
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    print(missing.to_string() if len(missing) else "  none")

    print("\n-- Weather value ranges (sanity: Karnataka should be roughly) --")
    ranges = df[["T2M", "T2M_MAX", "T2M_MIN", "PRECTOTCORR", "RH2M"]].agg(["min", "max", "mean"])
    print(ranges.round(2))
    print("  expect T2M roughly 15-40 C, PRECTOTCORR spikes in Jun-Sep (monsoon), RH2M 20-95%")

    print("\n-- NDVI/NDWI range (sanity: healthy sugarcane NDVI ~0.3-0.85) --")
    print(df[["ndvi_mean", "ndwi_mean"]].agg(["min", "max", "mean"]).round(3))

    low_conf = df[df["ndvi_count"] < NDVI_COUNT_WARN_THRESHOLD]
    low_conf_plot_months = low_conf[["plot_id", "year", "month"]].drop_duplicates()
    print(
        f"\n-- Plot-months with fewer than {NDVI_COUNT_WARN_THRESHOLD} valid NDVI pixels: "
        f"{len(low_conf_plot_months)} (these will need interpolation in Phase 3, not used as-is) --"
    )
    if len(low_conf_plot_months):
        print(low_conf_plot_months["month"].value_counts().sort_index().rename("count by month").to_string())


def main():
    print("Loading inputs...")
    plots, weather, soil, ndvi = load_inputs()

    print("Merging...")
    df = merge_all(plots, weather, soil, ndvi)

    df.to_csv(OUT_PATH, index=False)
    print(f"Wrote {OUT_PATH} ({len(df):,} rows)\n")

    sanity_check(df)


if __name__ == "__main__":
    main()
