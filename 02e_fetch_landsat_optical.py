"""
KIAAR — STEP 02e
Same-scene Landsat optical enrichment for every existing thermal scene.

Reads:
    data/processed/plots_master.gpkg
    data/processed/landsat_lst_observations.csv

Writes:
    data/processed/landsat_optical_observations.csv

Uses the EXACT Landsat 8/9 Collection 2 Tier-1 Level-2 scenes already
used by 08. This avoids a temporal mismatch between thermal and optical
signals.

Adds:
    NDVI
    EVI
    NDMI
    NBR
    NDWI
    NIR reflectance
    SWIR1 reflectance
    SWIR2 reflectance
    red reflectance
    blue reflectance
    QA aerosol class where available

These are scene-date plot-level observations, not monthly composites.
"""

import os

import ee
import geopandas as gpd
import pandas as pd
from shapely import force_2d

PROJECT_ID = "utopian-bonito-467617-p4"
PLOTS_PATH = "data/processed/plots_master.gpkg"
THERMAL_PATH = "data/processed/landsat_lst_observations.csv"
OUT_PATH = "data/processed/landsat_optical_observations.csv"

START_DATE = "2019-01-01"
END_DATE = "2025-12-31"
SCALE = 30

def build_fc(plots):
    plots = plots.to_crs(4326)
    features = []
    for _, row in plots.iterrows():
        geom = force_2d(row.geometry)
        if not geom.is_valid:
            geom = geom.buffer(0)
        if geom.is_empty:
            raise RuntimeError(f"Bad geometry: {row['plot_id']}")
        features.append(
            ee.Feature(
                ee.Geometry(geom.__geo_interface__),
                {"plot_id": str(row["plot_id"])}
            )
        )
    return ee.FeatureCollection(features)

def mask_landsat(img):
    qa = img.select("QA_PIXEL")
    clear = (
        qa.bitwiseAnd(1 << 0).eq(0)
        .And(qa.bitwiseAnd(1 << 1).eq(0))
        .And(qa.bitwiseAnd(1 << 2).eq(0))
        .And(qa.bitwiseAnd(1 << 3).eq(0))
        .And(qa.bitwiseAnd(1 << 4).eq(0))
        .And(qa.bitwiseAnd(1 << 5).eq(0))
    )

    radsat = img.select("QA_RADSAT").eq(0)

    # Optical scaling from USGS Collection 2 Level-2:
    # reflectance = DN * 0.0000275 - 0.2
    optical = (
        img.select(["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"])
        .multiply(0.0000275)
        .add(-0.2)
    )

    blue = optical.select("SR_B2")
    green = optical.select("SR_B3")
    red = optical.select("SR_B4")
    nir = optical.select("SR_B5")
    swir1 = optical.select("SR_B6")
    swir2 = optical.select("SR_B7")

    ndvi = nir.subtract(red).divide(nir.add(red)).rename("NDVI_LS")
    ndmi = nir.subtract(swir1).divide(nir.add(swir1)).rename("NDMI_LS")
    ndwi = green.subtract(nir).divide(green.add(nir)).rename("NDWI_LS")

    evi = (
        nir.subtract(red)
        .multiply(2.5)
        .divide(
            nir.add(
                red.multiply(6)
            ).subtract(
                blue.multiply(7.5)
            ).add(1)
        )
        .rename("EVI_LS")
    )

    nbr = nir.subtract(swir2).divide(nir.add(swir2)).rename("NBR_LS")

    img = (
        img.addBands(optical, overwrite=True)
        .addBands([ndvi, ndmi, ndwi, evi, nbr], overwrite=True)
        .updateMask(clear)
        .updateMask(radsat)
    )
    return img

def main():
    print("KIAAR — STEP 02e — same-scene Landsat optical")

    for p in [PLOTS_PATH, THERMAL_PATH]:
        if not os.path.exists(p):
            raise FileNotFoundError(p)

    thermal = pd.read_csv(THERMAL_PATH, low_memory=False)
    thermal["acquisition_date"] = pd.to_datetime(
        thermal["acquisition_date"], errors="coerce"
    )

    # Process unique scene IDs, then retain only scenes actually used
    # in the thermal layer.
    scenes = thermal[["scene_id", "acquisition_date", "sensor"]].drop_duplicates()
    print(f"Thermal scenes to enrich: {len(scenes)}")

    ee.Initialize(project=PROJECT_ID)
    plots = gpd.read_file(PLOTS_PATH)
    fc = build_fc(plots)

    rows = []

    for n, (_, scene) in enumerate(scenes.iterrows(), start=1):
        scene_id = str(scene["scene_id"])
        date = pd.Timestamp(scene["acquisition_date"]).strftime("%Y-%m-%d")
        sensor = str(scene["sensor"])

        collection_id = (
            "LANDSAT/LC09/C02/T1_L2"
            if sensor == "L9"
            else "LANDSAT/LC08/C02/T1_L2"
        )

        col = (
            ee.ImageCollection(collection_id)
            .filterDate(date, f"{date}T23:59:59")
            .filter(ee.Filter.eq("LANDSAT_PRODUCT_ID", scene_id))
        )

        if col.size().getInfo() == 0:
            print(f"[{n}/{len(scenes)}] NOT FOUND {scene_id}")
            continue

        image = mask_landsat(ee.Image(col.first()))

        reducer = (
            ee.Reducer.mean()
            .combine(
                reducer2=ee.Reducer.median(),
                sharedInputs=True
            )
            .combine(
                reducer2=ee.Reducer.count(),
                sharedInputs=True
            )
        )

        bands = [
            "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7",
            "NDVI_LS", "EVI_LS", "NDMI_LS", "NDWI_LS", "NBR_LS"
        ]

        stats = (
            image.select(bands)
            .reduceRegions(
                collection=fc,
                reducer=reducer,
                scale=SCALE,
                tileScale=4
            )
            .getInfo()["features"]
        )

        for f in stats:
            p = f["properties"]
            if p.get("NDVI_LS_count") is None or int(p["NDVI_LS_count"]) < 3:
                continue

            rows.append(
                {
                    "plot_id": p["plot_id"],
                    "acquisition_date": date,
                    "scene_id": scene_id,
                    "sensor": sensor,
                    "red_mean": p.get("SR_B4_mean"),
                    "nir_mean": p.get("SR_B5_mean"),
                    "swir1_mean": p.get("SR_B6_mean"),
                    "swir2_mean": p.get("SR_B7_mean"),
                    "blue_mean": p.get("SR_B2_mean"),
                    "green_mean": p.get("SR_B3_mean"),
                    "ndvi_mean_ls": p.get("NDVI_LS_mean"),
                    "ndvi_median_ls": p.get("NDVI_LS_median"),
                    "evi_mean_ls": p.get("EVI_LS_mean"),
                    "evi_median_ls": p.get("EVI_LS_median"),
                    "ndmi_mean_ls": p.get("NDMI_LS_mean"),
                    "ndmi_median_ls": p.get("NDMI_LS_median"),
                    "ndwi_mean_ls": p.get("NDWI_LS_mean"),
                    "nbr_mean_ls": p.get("NBR_LS_mean"),
                    "valid_optical_pixels": p.get("NDVI_LS_count"),
                }
            )

        print(f"[{n}/{len(scenes)}] {sensor} {date} → plot rows accumulated: {len(rows):,}")

    if not rows:
        raise RuntimeError("No same-scene optical data produced.")

    out = pd.DataFrame(rows)
    out.to_csv(OUT_PATH, index=False)

    print(f"Written: {OUT_PATH}")
    print(f"Rows: {len(out):,}")
    print(f"Plots: {out['plot_id'].nunique()}")

if __name__ == "__main__":
    main()
