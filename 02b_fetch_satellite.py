"""
Step 2b — Fetch monthly Sentinel-2 NDVI/NDWI per plot via Google Earth Engine.

Needs the one-time local auth: `python -c "import ee; ee.Authenticate()"`

Why MONTHLY rather than every satellite pass (~5 days):
  Sugarcane growth stage changes over weeks, not days, and Karnataka's
  monsoon clouds out a lot of individual Sentinel-2 passes anyway. A
  cloud-masked monthly median composite gives a much cleaner, more
  reliable NDVI/NDWI value per plot than trying to use every noisy
  individual pass. This also keeps the request count to Earth Engine
  manageable (~84 months x 80 plots instead of ~500+ passes x 80 plots).

Cloud masking used here is the QA60 band method — simple and won't
error out, but it's not the most precise method available (Sentinel-2's
official s2cloudless product does better, especially in heavy monsoon
months). Worth upgrading to s2cloudless later if you spot obviously
cloud-contaminated NDVI spikes when we plot this data in Phase 3 —
flagging that now so it's not a surprise.

Output:
  data/processed/ndvi_ndwi_monthly.csv
    columns: plot_id, year, month, ndvi_mean, ndvi_count, ndwi_mean, ndwi_count
    *_count = number of valid (non-cloud) 10m pixels used — treat any
    row with a very low count as unreliable; Phase 3 will interpolate
    over those gaps rather than trust them.

This script is resumable, same pattern as the weather/soil one: if you
stop it, re-running skips months already written to the CSV.
"""

import csv
import os

import ee
import geopandas as gpd
import pandas as pd
from shapely import force_2d

PROJECT_ID = "utopian-bonito-467617-p4"  # from your Earth Engine registration

PLOTS_PATH = "data/processed/plots_master.gpkg"
OUT_PATH = "data/processed/ndvi_ndwi_monthly.csv"

START_YEAR, START_MONTH = 2019, 1
END_YEAR, END_MONTH = 2025, 12  # inclusive

S2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"


def mask_s2_clouds(image):
    qa = image.select("QA60")
    cloud_bit = 1 << 10
    cirrus_bit = 1 << 11
    mask = qa.bitwiseAnd(cloud_bit).eq(0).And(qa.bitwiseAnd(cirrus_bit).eq(0))
    return image.updateMask(mask).divide(10000)


def add_indices(image):
    ndvi = image.normalizedDifference(["B8", "B4"]).rename("NDVI")
    ndwi = image.normalizedDifference(["B3", "B8"]).rename("NDWI")
    return image.addBands([ndvi, ndwi])


def month_range(start_year, start_month, end_year, end_month):
    y, m = start_year, start_month
    while (y, m) <= (end_year, end_month):
        yield y, m
        m += 1
        if m > 12:
            m = 1
            y += 1


def build_plot_feature_collection(plots: gpd.GeoDataFrame) -> ee.FeatureCollection:
    plots_wgs84 = plots.to_crs(4326)
    features = []
    for _, row in plots_wgs84.iterrows():
        geom_2d = force_2d(row.geometry)  # strip leftover Z=0 — ee.Geometry only accepts 2D
        geom = ee.Geometry(geom_2d.__geo_interface__)
        feat = ee.Feature(geom, {"plot_id": row["plot_id"]})
        features.append(feat)
    return ee.FeatureCollection(features)


def fetch_month(fc: ee.FeatureCollection, year: int, month: int) -> list:
    start = ee.Date.fromYMD(year, month, 1)
    end = start.advance(1, "month")

    col = (
        ee.ImageCollection(S2_COLLECTION)
        .filterBounds(fc)
        .filterDate(start, end)
        .map(mask_s2_clouds)
        .map(add_indices)
    )

    if col.size().getInfo() == 0:
        return []  # no usable imagery this month (e.g. deep monsoon)

    composite = col.select(["NDVI", "NDWI"]).median()

    reducer = ee.Reducer.mean().combine(reducer2=ee.Reducer.count(), sharedInputs=True)
    stats = composite.reduceRegions(collection=fc, reducer=reducer, scale=10, tileScale=4)

    features = stats.getInfo()["features"]
    rows = []
    for f in features:
        props = f["properties"]
        rows.append(
            {
                "plot_id": props.get("plot_id"),
                "year": year,
                "month": month,
                "ndvi_mean": props.get("NDVI_mean"),
                "ndvi_count": props.get("NDVI_count"),
                "ndwi_mean": props.get("NDWI_mean"),
                "ndwi_count": props.get("NDWI_count"),
            }
        )
    return rows


def main():
    print(f"Initializing Earth Engine with project {PROJECT_ID}...")
    ee.Initialize(project=PROJECT_ID)

    plots = gpd.read_file(PLOTS_PATH)
    fc = build_plot_feature_collection(plots)

    already_done = set()
    if os.path.exists(OUT_PATH):
        existing = pd.read_csv(OUT_PATH)
        already_done = set(zip(existing["year"], existing["month"]))
        print(f"Found {len(already_done)} month(s) already fetched — resuming.")

    fieldnames = ["plot_id", "year", "month", "ndvi_mean", "ndvi_count", "ndwi_mean", "ndwi_count"]
    write_header = not os.path.exists(OUT_PATH)

    with open(OUT_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()

        months = list(month_range(START_YEAR, START_MONTH, END_YEAR, END_MONTH))
        for year, month in months:
            if (year, month) in already_done:
                continue
            print(f"  {year}-{month:02d} ...", end=" ")
            try:
                rows = fetch_month(fc, year, month)
                for row in rows:
                    writer.writerow(row)
                f.flush()
                print(f"{len(rows)} plots" if rows else "no usable imagery, skipped")
            except Exception as e:
                print(f"FAILED (will retry on next run): {e}")

    print(f"\nDone. Written to {OUT_PATH}")


if __name__ == "__main__":
    main()
