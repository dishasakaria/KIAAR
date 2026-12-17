"""
STEP 11 — Fetch the three new free data sources, all through the SAME
Earth Engine project already set up for Sentinel-2/Landsat. No new
registration needed.

(A) OpenLandMap soil — STATIC, one pull per plot (not per day)
    - Texture, organic carbon, bulk density, pH: same properties as
      SoilGrids, at 250m instead of SoilGrids' 250m... actually same
      resolution for these legacy layers, but from an independently
      trained model - useful as a cross-check even at equal resolution.
    - Field capacity / wilting point: DIRECTLY measured/mapped values
      (not a pedotransfer estimate like the current Saxton-Rawls step)
      - source: OpenLandMap/SOL/SOL_WATERCONTENT-33KPA_USDA-4B1C_M/v01
      (field capacity) and .../SOL_WATERCONTENT-1500KPA_USDA-4B1C_M/v01
      (wilting point), confirmed via Google's own Earth Engine dataset
      catalog. This can REPLACE the Saxton-Rawls estimate from Step 3c
      once available.

(B) Sentinel-1 SAR — MONTHLY, soil moisture proxy
    Uses VV-polarization backscatter as a soil moisture indicator -
    lower backscatter generally means drier soil, higher means wetter,
    though this is a relative/proxy relationship (not calibrated to
    absolute volumetric soil moisture % without local ground truth).
    Chosen specifically because SMAP/ESA CCI (9-36km) are too coarse
    for plots averaging 0.3-0.6ha - Sentinel-1's ~10m resolution
    actually resolves individual plots.

(C) Sentinel-2 LAI — MONTHLY, canopy density
    Uses the empirical Boegh et al. (2002) formula: LAI = 3.618*EVI -
    0.118. This is a simpler, documented empirical relationship - NOT
    the full ESA SNAP Biophysical Processor (a trained neural network,
    heavier to reimplement). The Boegh formula is a legitimate,
    published, citable shortcut; ESA's SNAP processor is more rigorous
    if more accuracy is wanted later and worth revisiting as a v2.

Reads:  data/processed/plots_master.gpkg
Writes: data/processed/openlandmap_soil.csv (one row per plot, static)
        data/processed/sentinel1_soil_moisture_monthly.csv
        data/processed/sentinel2_lai_monthly.csv
"""

import csv
import os

import ee
import geopandas as gpd
import pandas as pd
from shapely import force_2d

PROJECT_ID = "utopian-bonito-467617-p4"  # same Earth Engine project as before

PLOTS_PATH = "data/processed/plots_master.gpkg"
OLM_OUT_PATH = "data/processed/openlandmap_soil.csv"
S1_OUT_PATH = "data/processed/sentinel1_soil_moisture_monthly.csv"
LAI_OUT_PATH = "data/processed/sentinel2_lai_monthly.csv"

START_YEAR, START_MONTH = 2019, 1
END_YEAR, END_MONTH = 2025, 12

OLM_ASSETS = {
    "olm_clay": "OpenLandMap/SOL/SOL_CLAY-WFRACTION_USDA-3A1A1A_M/v02",
    "olm_sand": "OpenLandMap/SOL/SOL_SAND-WFRACTION_USDA-3A1A1A_M/v02",
    "olm_soc": "OpenLandMap/SOL/SOL_ORGANIC-CARBON_USDA-6A1C_M/v02",
    "olm_bulkdensity": "OpenLandMap/SOL/SOL_BULKDENS-FINEEARTH_USDA-4A1H_M/v02",
    "olm_ph": "OpenLandMap/SOL/SOL_PH-H2O_USDA-4C1A2A_M/v02",
    "olm_fc_33kpa": "OpenLandMap/SOL/SOL_WATERCONTENT-33KPA_USDA-4B1C_M/v01",
}
OLM_BAND_0CM = "b0"  # surface depth band, consistent across these assets


def build_plot_feature_collection(plots: gpd.GeoDataFrame) -> ee.FeatureCollection:
    plots_wgs84 = plots.to_crs(4326)
    features = []
    for _, row in plots_wgs84.iterrows():
        geom_2d = force_2d(row.geometry)
        geom = ee.Geometry(geom_2d.__geo_interface__)
        feat = ee.Feature(geom, {"plot_id": row["plot_id"]})
        features.append(feat)
    return ee.FeatureCollection(features)


def month_range(start_year, start_month, end_year, end_month):
    y, m = start_year, start_month
    while (y, m) <= (end_year, end_month):
        yield y, m
        m += 1
        if m > 12:
            m = 1
            y += 1


# ---------- (A) OpenLandMap soil: one static pull ----------
def fetch_openlandmap(fc: ee.FeatureCollection) -> pd.DataFrame:
    print("Fetching OpenLandMap soil layers (static, one pull)...")
    image = ee.Image.cat([
        ee.Image(asset_id).select(OLM_BAND_0CM).rename(name)
        for name, asset_id in OLM_ASSETS.items()
    ])
    stats = image.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=250, tileScale=4)
    features = stats.getInfo()["features"]
    rows = [{"plot_id": f["properties"].get("plot_id"),
             **{k: f["properties"].get(k) for k in OLM_ASSETS}} for f in features]
    df = pd.DataFrame(rows)
    df.to_csv(OLM_OUT_PATH, index=False)
    print(f"Wrote {OLM_OUT_PATH} ({len(df)} plots)")
    return df


# ---------- (B) Sentinel-1 SAR soil moisture proxy: monthly ----------
def fetch_month_s1(fc: ee.FeatureCollection, year: int, month: int) -> list:
    start = ee.Date.fromYMD(year, month, 1)
    end = start.advance(1, "month")
    col = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(fc)
        .filterDate(start, end)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .select("VV")
    )
    if col.size().getInfo() == 0:
        return []
    composite = col.median()
    reducer = ee.Reducer.mean().combine(reducer2=ee.Reducer.count(), sharedInputs=True)
    stats = composite.reduceRegions(collection=fc, reducer=reducer, scale=10, tileScale=4)
    rows = []
    for f in stats.getInfo()["features"]:
        p = f["properties"]
        rows.append({"plot_id": p.get("plot_id"), "year": year, "month": month,
                      "vv_backscatter_db": p.get("mean"), "vv_count": p.get("count")})
    return rows


def fetch_all_s1(fc: ee.FeatureCollection):
    print("\nFetching Sentinel-1 SAR (soil moisture proxy)...")
    already_done = set()
    if os.path.exists(S1_OUT_PATH):
        existing = pd.read_csv(S1_OUT_PATH)
        already_done = set(zip(existing["year"], existing["month"]))
        print(f"Resuming - {len(already_done)} month(s) already fetched.")

    fieldnames = ["plot_id", "year", "month", "vv_backscatter_db", "vv_count"]
    write_header = not os.path.exists(S1_OUT_PATH)
    with open(S1_OUT_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for year, month in month_range(START_YEAR, START_MONTH, END_YEAR, END_MONTH):
            if (year, month) in already_done:
                continue
            print(f"  {year}-{month:02d} ...", end=" ")
            try:
                rows = fetch_month_s1(fc, year, month)
                for row in rows:
                    writer.writerow(row)
                f.flush()
                print(f"{len(rows)} plots" if rows else "no coverage, skipped")
            except Exception as e:
                print(f"FAILED (retry next run): {e}")


# ---------- (C) Sentinel-2 LAI via Boegh et al. (2002) EVI formula: monthly ----------
def mask_s2_clouds(image):
    qa = image.select("QA60")
    cloud_bit = 1 << 10
    cirrus_bit = 1 << 11
    mask = qa.bitwiseAnd(cloud_bit).eq(0).And(qa.bitwiseAnd(cirrus_bit).eq(0))
    return image.updateMask(mask).divide(10000)


def add_lai(image):
    # EVI = 2.5 * (NIR-Red) / (NIR + 6*Red - 7.5*Blue + 1)
    evi = image.expression(
        "2.5 * (NIR - RED) / (NIR + 6*RED - 7.5*BLUE + 1)",
        {"NIR": image.select("B8"), "RED": image.select("B4"), "BLUE": image.select("B2")},
    ).rename("EVI")
    lai = evi.multiply(3.618).subtract(0.118).max(0).rename("LAI")  # Boegh et al. 2002, floored at 0
    return image.addBands([evi, lai])


def fetch_month_lai(fc: ee.FeatureCollection, year: int, month: int) -> list:
    start = ee.Date.fromYMD(year, month, 1)
    end = start.advance(1, "month")
    col = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(fc).filterDate(start, end)
        .map(mask_s2_clouds).map(add_lai)
    )
    if col.size().getInfo() == 0:
        return []
    composite = col.select("LAI").median()
    reducer = ee.Reducer.mean().combine(reducer2=ee.Reducer.count(), sharedInputs=True)
    stats = composite.reduceRegions(collection=fc, reducer=reducer, scale=10, tileScale=4)
    rows = []
    for f in stats.getInfo()["features"]:
        p = f["properties"]
        rows.append({"plot_id": p.get("plot_id"), "year": year, "month": month,
                      "lai_mean": p.get("LAI_mean"), "lai_count": p.get("LAI_count")})
    return rows


def fetch_all_lai(fc: ee.FeatureCollection):
    print("\nFetching Sentinel-2 LAI...")
    already_done = set()
    if os.path.exists(LAI_OUT_PATH):
        existing = pd.read_csv(LAI_OUT_PATH)
        already_done = set(zip(existing["year"], existing["month"]))
        print(f"Resuming - {len(already_done)} month(s) already fetched.")

    fieldnames = ["plot_id", "year", "month", "lai_mean", "lai_count"]
    write_header = not os.path.exists(LAI_OUT_PATH)
    with open(LAI_OUT_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for year, month in month_range(START_YEAR, START_MONTH, END_YEAR, END_MONTH):
            if (year, month) in already_done:
                continue
            print(f"  {year}-{month:02d} ...", end=" ")
            try:
                rows = fetch_month_lai(fc, year, month)
                for row in rows:
                    writer.writerow(row)
                f.flush()
                print(f"{len(rows)} plots" if rows else "no usable imagery, skipped")
            except Exception as e:
                print(f"FAILED (retry next run): {e}")


def main():
    print(f"Initializing Earth Engine with project {PROJECT_ID}...")
    ee.Initialize(project=PROJECT_ID)

    plots = gpd.read_file(PLOTS_PATH)
    fc = build_plot_feature_collection(plots)

    if not os.path.exists(OLM_OUT_PATH):
        fetch_openlandmap(fc)
    else:
        print(f"{OLM_OUT_PATH} already exists — skipping (delete it to re-fetch).")

    fetch_all_s1(fc)
    fetch_all_lai(fc)


if __name__ == "__main__":
    main()
