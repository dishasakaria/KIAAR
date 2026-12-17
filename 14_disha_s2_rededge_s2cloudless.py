"""
Disha Step 2 — Sentinel-2 red-edge + improved cloud masking.

Purpose
-------
Create a PARALLEL Sentinel-2 monthly product using the official
COPERNICUS/S2_CLOUD_PROBABILITY collection instead of the existing QA60
mask. The original ndvi_ndwi_monthly.csv is not overwritten.

Inputs
------
  data/processed/plots_master.gpkg

Earth Engine collections
------------------------
  COPERNICUS/S2_SR_HARMONIZED
  COPERNICUS/S2_CLOUD_PROBABILITY

Outputs
-------
  data/processed/disha_s2_rededge_monthly.csv

For each plot/month the output contains:
  NDVI, NDWI, NDRE using B8A/B5, B8A/B6, B8A/B7,
  mean red-edge reflectances, counts, source-image count,
  and a valid-pixel fraction proxy for the monthly composite.

Notes
-----
  - B5/B6/B7/B8A are 20 m Sentinel-2 bands.
  - s2cloudless probability is 0–100; MAX_CLOUD_PROBABILITY is configurable.
  - This is a candidate/enhancement dataset, not yet the production ML input.
"""

import csv
import os
from pathlib import Path

import ee
import geopandas as gpd
from shapely import force_2d

PROJECT_ID = "utopian-bonito-467617-p4"
PLOTS_PATH = "data/processed/plots_master.gpkg"
OUT_PATH = "data/processed/disha_s2_rededge_monthly.csv"

START_YEAR, START_MONTH = 2019, 1
END_YEAR, END_MONTH = 2025, 12
MAX_CLOUD_PROBABILITY = 45
SCALE = 20
MIN_VALID_PIXELS = 3


def month_range(start_year, start_month, end_year, end_month):
    y, m = start_year, start_month
    while (y, m) <= (end_year, end_month):
        yield y, m
        m += 1
        if m > 12:
            m = 1
            y += 1


def build_plot_feature_collection(plots: gpd.GeoDataFrame) -> ee.FeatureCollection:
    plots = plots.to_crs(4326)
    features = []
    for _, row in plots.iterrows():
        geom = force_2d(row.geometry)
        if not geom.is_valid:
            geom = geom.buffer(0)
        if geom.is_empty:
            raise RuntimeError(f"Empty geometry for {row['plot_id']}")
        features.append(
            ee.Feature(
                ee.Geometry(geom.__geo_interface__),
                {"plot_id": str(row["plot_id"])},
            )
        )
    return ee.FeatureCollection(features)


def mask_edges(img):
    # GEE catalog guidance: guard against bad scene-edge data with 20/60m masks.
    return img.updateMask(img.select("B8A").mask().updateMask(img.select("B9").mask()))


def add_cloud_mask(sr_img):
    cloud = ee.Image(sr_img.get("cloud_mask")).select("probability")
    return sr_img.updateMask(cloud.lt(MAX_CLOUD_PROBABILITY))


def add_indices(img):
    # Keep calculations at 20 m using B8A so all NDRE candidates share a resolution.
    ndvi = img.normalizedDifference(["B8A", "B4"]).rename("NDVI_RE")
    ndwi = img.normalizedDifference(["B3", "B8A"]).rename("NDWI_RE")
    ndre_b5 = img.normalizedDifference(["B8A", "B5"]).rename("NDRE_B5")
    ndre_b6 = img.normalizedDifference(["B8A", "B6"]).rename("NDRE_B6")
    ndre_b7 = img.normalizedDifference(["B8A", "B7"]).rename("NDRE_B7")
    return img.addBands([ndvi, ndwi, ndre_b5, ndre_b6, ndre_b7])


def fetch_month(fc, year, month):
    start = ee.Date.fromYMD(year, month, 1)
    end = start.advance(1, "month")
    criteria = ee.Filter.And(ee.Filter.bounds(fc), ee.Filter.date(start, end))

    sr = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filter(criteria)
        .map(mask_edges)
    )
    clouds = ee.ImageCollection("COPERNICUS/S2_CLOUD_PROBABILITY").filter(criteria)

    joined = ee.Join.saveFirst("cloud_mask").apply(
        primary=sr,
        secondary=clouds,
        condition=ee.Filter.equals(leftField="system:index", rightField="system:index"),
    )
    col = ee.ImageCollection(joined).map(add_cloud_mask).map(add_indices)

    if col.size().getInfo() == 0:
        return []

    composite = col.select(
        ["NDVI_RE", "NDWI_RE", "NDRE_B5", "NDRE_B6", "NDRE_B7", "B5", "B6", "B7", "B8A"]
    ).median()

    reducer = ee.Reducer.mean().combine(
        reducer2=ee.Reducer.count(), sharedInputs=True
    )
    stats = composite.reduceRegions(
        collection=fc, reducer=reducer, scale=SCALE, tileScale=4
    ).getInfo()["features"]

    # Use count from B8A as the comparable 20m valid-pixel indicator.
    rows = []
    for f in stats:
        p = f["properties"]
        valid = p.get("B8A_count")
        if valid is None or int(valid) < MIN_VALID_PIXELS:
            continue
        rows.append(
            {
                "plot_id": p.get("plot_id"),
                "year": year,
                "month": month,
                "ndvi_s2cloudless_mean": p.get("NDVI_RE_mean"),
                "ndwi_s2cloudless_mean": p.get("NDWI_RE_mean"),
                "ndre_b5_mean": p.get("NDRE_B5_mean"),
                "ndre_b6_mean": p.get("NDRE_B6_mean"),
                "ndre_b7_mean": p.get("NDRE_B7_mean"),
                "rededge_b5_mean": p.get("B5_mean"),
                "rededge_b6_mean": p.get("B6_mean"),
                "rededge_b7_mean": p.get("B7_mean"),
                "nir_b8a_mean": p.get("B8A_mean"),
                "valid_20m_pixels": valid,
            }
        )
    return rows


def main():
    Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    print(f"Initializing Earth Engine project: {PROJECT_ID}")
    ee.Initialize(project=PROJECT_ID)
    plots = gpd.read_file(PLOTS_PATH)
    fc = build_plot_feature_collection(plots)

    done = set()
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH, newline="") as f:
            r = csv.DictReader(f)
            for row in r:
                done.add((int(row["year"]), int(row["month"])))
        print(f"Resuming: {len(done)} month(s) already complete")

    fields = [
        "plot_id", "year", "month", "ndvi_s2cloudless_mean", "ndwi_s2cloudless_mean",
        "ndre_b5_mean", "ndre_b6_mean", "ndre_b7_mean", "rededge_b5_mean",
        "rededge_b6_mean", "rededge_b7_mean", "nir_b8a_mean", "valid_20m_pixels"
    ]
    write_header = not os.path.exists(OUT_PATH)
    with open(OUT_PATH, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            w.writeheader()
        for year, month in month_range(START_YEAR, START_MONTH, END_YEAR, END_MONTH):
            if (year, month) in done:
                continue
            print(f"  {year}-{month:02d} ...", end=" ")
            try:
                rows = fetch_month(fc, year, month)
                w.writerows(rows)
                f.flush()
                print(f"{len(rows)} plot rows")
            except Exception as e:
                print(f"FAILED: {e}")

    print(f"Finished: {OUT_PATH}")


if __name__ == "__main__":
    main()
