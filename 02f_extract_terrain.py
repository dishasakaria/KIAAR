"""
KIAAR — STEP 02f
30 m terrain/topographic enrichment.

Uses:
    COPERNICUS/DEM/GLO30_2024_1

Writes:
    data/processed/terrain_plot_features.csv

Adds:
    elevation_mean_m
    elevation_median_m
    slope_mean_deg
    slope_median_deg
    aspect_sin
    aspect_cos

Terrain is static, so this is fetched once and reused downstream.
"""

import os

import ee
import geopandas as gpd
import pandas as pd
from shapely import force_2d

PROJECT_ID = "utopian-bonito-467617-p4"
PLOTS_PATH = "data/processed/plots_master.gpkg"
OUT_PATH = "data/processed/terrain_plot_features.csv"

SCALE = 30

def build_fc(plots):
    plots = plots.to_crs(4326)
    features = []
    for _, row in plots.iterrows():
        geom = force_2d(row.geometry)
        if not geom.is_valid:
            geom = geom.buffer(0)
        features.append(
            ee.Feature(
                ee.Geometry(geom.__geo_interface__),
                {"plot_id": str(row["plot_id"])}
            )
        )
    return ee.FeatureCollection(features)

def main():
    if not os.path.exists(PLOTS_PATH):
        raise FileNotFoundError(PLOTS_PATH)

    ee.Initialize(project=PROJECT_ID)
    plots = gpd.read_file(PLOTS_PATH)
    fc = build_fc(plots)

    dem = (
        ee.ImageCollection(
            "COPERNICUS/DEM/GLO30_2024_1"
        )
        .mosaic()
        .select("DEM")
    )

    terrain = ee.Terrain.products(dem)

    aspect_rad = terrain.select("aspect").multiply(3.141592653589793 / 180.0)
    terrain = terrain.addBands([
        aspect_rad.sin().rename("aspect_sin"),
        aspect_rad.cos().rename("aspect_cos"),
    ])

    reducer = (
        ee.Reducer.mean()
        .combine(
            reducer2=ee.Reducer.median(),
            sharedInputs=True
        )
    )

    stats = (
        terrain.select(
            ["elevation", "slope", "aspect_sin", "aspect_cos"]
        )
        .reduceRegions(
            collection=fc,
            reducer=reducer,
            scale=SCALE,
            tileScale=4
        )
        .getInfo()["features"]
    )

    rows = []
    for f in stats:
        p = f["properties"]
        rows.append(
            {
                "plot_id": p["plot_id"],
                "elevation_mean_m": p.get("elevation_mean"),
                "elevation_median_m": p.get("elevation_median"),
                "slope_mean_deg": p.get("slope_mean"),
                "slope_median_deg": p.get("slope_median"),
                "aspect_sin_mean": p.get("aspect_sin_mean"),
                "aspect_cos_mean": p.get("aspect_cos_mean"),
            }
        )

    out = pd.DataFrame(rows)
    out.to_csv(OUT_PATH, index=False)

    print(f"Written: {OUT_PATH}")
    print(f"Plots: {len(out)}")

if __name__ == "__main__":
    main()
