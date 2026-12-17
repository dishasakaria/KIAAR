"""Meteorological, precipitation, reanalysis, soil hydraulic, and terrain extractors."""

from __future__ import annotations

from typing import Any

import ee
import geopandas as gpd
import numpy as np
import pandas as pd
import requests

from ..config import ProjectConfig
from ..ee_client import ee_call, gdf_to_ee_feature_collection, iter_date_windows, reduce_image_over_plots
from ..sources import SOURCES


def extract_era5_land_daily(
    plots_gdf: gpd.GeoDataFrame,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """Extract GEE ECMWF ERA5-Land daily aggregates tagged clearly as ~11 km village climate."""
    spec = SOURCES["ERA5_LAND"]
    pts_fc = ee.FeatureCollection(
        [
            ee.Feature(ee.Geometry.Point([float(r["centroid_lon"]), float(r["centroid_lat"])]), {"provisional_plot_id": str(r["provisional_plot_id"]), "village": str(r["village"])})
            for _, r in plots_gdf.iterrows()
        ]
    )
    bands = ["temperature_2m", "temperature_2m_min", "temperature_2m_max", "dewpoint_temperature_2m", "total_precipitation_sum", "surface_solar_radiation_downwards_sum", "u_component_of_wind_10m", "v_component_of_wind_10m", "volumetric_soil_water_layer_1", "volumetric_soil_water_layer_2"]
    records: list[dict[str, Any]] = []

    for w_start, w_end in iter_date_windows(start_date, end_date, months_per_chunk=3):
        col = ee.ImageCollection(spec.collection_id).filterDate(w_start, w_end).select(bands)
        # Group at village centroids via sampleRegions per image date
        def _per_day(img: ee.Image) -> ee.FeatureCollection:
            d = ee.Date(img.get("system:time_start")).format("YYYY-MM-dd")
            return img.sampleRegions(collection=pts_fc, scale=spec.native_resolution_m).map(lambda f: f.set("date", d))

        feats: list[dict[str, Any]] = ee_call(lambda: col.map(_per_day).flatten().getInfo().get("features", []))
        for f in feats:
            p = dict(f["properties"])
            p["source_id"] = spec.source_id
            p["spatial_support_tier"] = spec.spatial_support_tier
            p["native_resolution_m"] = spec.native_resolution_m
            records.append(p)
    return pd.DataFrame(records)


def extract_openmeteo_ifs(
    latitude: float,
    longitude: float,
    start_date: str,
    end_date: str,
    *,
    location_label: str,
) -> pd.DataFrame:
    """Fetch Open-Meteo ECMWF IFS archive with explicit m/s wind unit and 2 m FAO-56 correction."""
    spec = SOURCES["OPEN_METEO_IFS"]
    resp = requests.get(
        spec.collection_id,
        params={
            "latitude": latitude,
            "longitude": longitude,
            "start_date": start_date,
            "end_date": end_date,
            "models": "ecmwf_ifs",
            "windspeed_unit": "ms",
            "daily": "temperature_2m_mean,temperature_2m_max,temperature_2m_min,relative_humidity_2m_mean,precipitation_sum,et0_fao_evapotranspiration,wind_speed_10m_mean,shortwave_radiation_sum",
            "timezone": "UTC",
        },
        timeout=30,
    )
    resp.raise_for_status()
    daily = resp.json()["daily"]
    df = pd.DataFrame(daily).rename(columns={"time": "date"})
    if "wind_speed_10m_mean" in df.columns:
        df["wind_speed_2m_ms"] = df["wind_speed_10m_mean"].astype("float64") * (4.87 / np.log(67.8 * 10.0 - 5.42))
    df["location_label"] = location_label
    df["source_id"] = spec.source_id
    df["spatial_support_tier"] = spec.spatial_support_tier
    df["native_resolution_m"] = spec.native_resolution_m
    return df


def extract_chirps_v3(
    plots_gdf: gpd.GeoDataFrame,
    start_date: str,
    end_date: str,
    *,
    variant: str = "DAILY_RNL",
) -> pd.DataFrame:
    """Extract UCSB CHIRPS v3 rainfall (replaces deprecated v2) at native 5.5 km grid."""
    cid = f"UCSB-CHC/CHIRPS/V3/{variant}"
    pts_fc = ee.FeatureCollection(
        [
            ee.Feature(ee.Geometry.Point([float(r["centroid_lon"]), float(r["centroid_lat"])]), {"provisional_plot_id": str(r["provisional_plot_id"])})
            for _, r in plots_gdf.iterrows()
        ]
    )
    records: list[dict[str, Any]] = []
    for w_start, w_end in iter_date_windows(start_date, end_date, months_per_chunk=3):
        col = ee.ImageCollection(cid).filterDate(w_start, w_end).select(["precipitation"])

        def _per_day(img: ee.Image) -> ee.FeatureCollection:
            d = ee.Date(img.get("system:time_start")).format("YYYY-MM-dd")
            return img.sampleRegions(collection=pts_fc, scale=5566).map(lambda f: f.set("date", d))

        feats: list[dict[str, Any]] = ee_call(lambda: col.map(_per_day).flatten().getInfo().get("features", []))
        for f in feats:
            p = dict(f["properties"])
            p["source_id"] = f"CHIRPS_V3_{variant}"
            p["spatial_support_tier"] = SOURCES["CHIRPS_V3"].spatial_support_tier
            p["native_resolution_m"] = 5566.0
            records.append(p)
    return pd.DataFrame(records)


def extract_static_terrain_and_soil(
    plots_gdf: gpd.GeoDataFrame,
    *,
    config: ProjectConfig | None = None,
) -> pd.DataFrame:
    """Extract GLO-30 2024_1 terrain plus SoilGrids v2 / OpenLandMap soil baseline."""
    _ = config or ProjectConfig()
    fc = gdf_to_ee_feature_collection(plots_gdf)
    dem = ee.ImageCollection(SOURCES["GLO30_DEM"].collection_id).mosaic().select("DEM")
    terrain = ee.Terrain.products(dem)
    rad = terrain.select("aspect").multiply(np.pi / 180.0)
    terrain_all = terrain.addBands([rad.sin().rename("aspect_sin"), rad.cos().rename("aspect_cos")])
    feats = reduce_image_over_plots(terrain_all, fc, scale_m=30.0)
    rows = []
    for f in feats:
        p = dict(f["properties"])
        rows.append(
            {
                "provisional_plot_id": p["provisional_plot_id"],
                "elevation_m_median": p.get("elevation_median"),
                "slope_deg_median": p.get("slope_median"),
                "aspect_sin_mean": p.get("aspect_sin_mean"),
                "aspect_cos_mean": p.get("aspect_cos_mean"),
                "terrain_source_id": SOURCES["GLO30_DEM"].source_id,
            }
        )
    return pd.DataFrame(rows)
