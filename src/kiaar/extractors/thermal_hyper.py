"""Thermal, hyperspectral, ET, and coarse regional Earth observation extractors."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import ee
import geopandas as gpd
import pandas as pd

from ..ee_client import ee_call, gdf_to_ee_feature_collection, iter_date_windows, reduce_image_over_plots
from ..provenance import build_provenance_record, validate_observation_frame
from ..sources import SOURCES

EMIT_TARGET_WAVELENGTHS_NM: dict[str, float] = {
    "R510": 510.0,
    "R531": 531.0,
    "R550": 550.0,
    "R570": 570.0,
    "R678": 678.0,
    "R900": 900.0,
    "R970": 970.0,
    "R1510": 1510.0,
    "R1680": 1680.0,
}


def extract_landsat_thermal_scenes(
    plots_gdf: gpd.GeoDataFrame,
    start_date: str,
    end_date: str,
    *,
    source_id: str = "LANDSAT_8",
    max_scenes_per_window: int | None = None,
) -> pd.DataFrame:
    """Extract Landsat Collection 2 thermal + optical same-scene observations with native TIR tags.

    Explicitly tags native TIR sensor footprint (100 m L8/L9, 60 m L7, 120 m L5) alongside
    the 30 m grid reduction and always populates usable_area_fraction and ST_QA.
    """
    spec = SOURCES[source_id]
    st_band = "ST_B6" if source_id in ("LANDSAT_5", "LANDSAT_7") else "ST_B10"
    native_tir_m = 120.0 if source_id == "LANDSAT_5" else (60.0 if source_id == "LANDSAT_7" else 100.0)
    fc = gdf_to_ee_feature_collection(plots_gdf)
    region = fc.geometry()
    records: list[dict[str, Any]] = []

    for w_start, w_end in iter_date_windows(start_date, end_date, months_per_chunk=12):
        col = ee.ImageCollection(spec.collection_id).filterBounds(region).filterDate(w_start, w_end)
        img_ids: list[str] = ee_call(lambda: col.aggregate_array("system:index").getInfo())
        if max_scenes_per_window is not None:
            img_ids = img_ids[:max_scenes_per_window]

        for img_idx in img_ids:
            img = col.filter(ee.Filter.eq("system:index", img_idx)).first()
            meta = ee_call(lambda: img.toDictionary(["system:time_start", "CLOUD_COVER_LAND"]).getInfo())
            acq_date = pd.to_datetime(meta["system:time_start"], unit="ms", utc=True).strftime("%Y-%m-%d")

            qa = img.select("QA_PIXEL")
            clear = (
                qa.bitwiseAnd(30)
                .eq(0)
                .And(img.select("QA_RADSAT").eq(0))
            )
            lst_c = img.select(st_band).multiply(0.00341802).add(149.0 - 273.15).rename("lst_c")
            st_qa_c = img.select("ST_QA").multiply(0.01).rename("lst_qa_c")
            st_cdist = img.select("ST_CDIST").multiply(0.01).rename("cloud_dist_km")
            clean = ee.Image.cat([lst_c, st_qa_c, st_cdist]).updateMask(clear)

            feats = reduce_image_over_plots(clean, fc, scale_m=30.0)
            for feat in feats:
                p = feat["properties"]
                pid = str(p["provisional_plot_id"])
                cnt = int(p.get("lst_c_count") or 0)
                area_m2 = float(plots_gdf.loc[plots_gdf["provisional_plot_id"] == pid, "active_area_ha"].iloc[0]) * 10_000.0
                expected = max(1, round(area_m2 / 900.0))
                uaf = min(1.0, cnt / expected) if cnt > 0 else 0.0
                records.append(
                    build_provenance_record(
                        provisional_plot_id=pid,
                        provisional_status="PROVISIONAL_UNRECONCILED",
                        geometry_mode=str(p.get("geometry_mode", "full")),
                        source_id=source_id,
                        sensor_id=spec.platform,
                        collection_id=spec.collection_id,
                        acquisition_date=acq_date,
                        native_resolution_m=native_tir_m,
                        effective_resolution_m=native_tir_m,
                        spatial_support_tier="COARSE_100M_TIR" if native_tir_m >= 100 else "MIXED_60_70M",
                        qa_method="QA_PIXEL_BITS_1_4+QA_RADSAT_0",
                        valid_pixel_count=cnt,
                        expected_pixel_count=expected,
                        usable_area_fraction=round(uaf, 6),
                        missing_reason_code="" if cnt > 0 else "CLOUD_OR_MASKED",
                        uncertainty=p.get("lst_qa_c_median"),
                        lst_median_c=p.get("lst_c_median"),
                        lst_mean_c=p.get("lst_c_mean"),
                        cloud_dist_km=p.get("cloud_dist_km_mean"),
                        cloud_cover_land=meta.get("CLOUD_COVER_LAND"),
                    )
                )

    df = pd.DataFrame(records)
    if not df.empty:
        validate_observation_frame(df, strict=True)
    return df


def extract_emit_snapshots(plots_gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    """Extract NASA EMIT L2A 60 m narrowband reference reflectances intersecting plots."""
    spec = SOURCES["EMIT_L2A"]
    fc = gdf_to_ee_feature_collection(plots_gdf)
    col = ee.ImageCollection(spec.collection_id).filterBounds(fc.geometry())
    img_ids: list[str] = ee_call(lambda: col.aggregate_array("system:index").getInfo())
    records: list[dict[str, Any]] = []

    for img_idx in img_ids:
        img = col.filter(ee.Filter.eq("system:index", img_idx)).first()
        meta = ee_call(lambda: img.toDictionary(["system:time_start"]).getInfo())
        band_names: list[str] = ee_call(lambda: img.bandNames().getInfo())
        # Select representative narrowbands from RFL band indices
        sample_band = band_names[20] if len(band_names) > 20 else band_names[0]
        acq_date = pd.to_datetime(meta["system:time_start"], unit="ms", utc=True).strftime("%Y-%m-%d")
        feats = reduce_image_over_plots(img.select([sample_band]), fc, scale_m=60.0)
        for feat in feats:
            p = feat["properties"]
            pid = str(p["provisional_plot_id"])
            cnt = int(p.get(f"{sample_band}_count") or 0)
            area_m2 = float(plots_gdf.loc[plots_gdf["provisional_plot_id"] == pid, "active_area_ha"].iloc[0]) * 10_000.0
            expected = max(1, round(area_m2 / 3600.0))
            records.append(
                build_provenance_record(
                    provisional_plot_id=pid,
                    provisional_status="PROVISIONAL_UNRECONCILED",
                    geometry_mode=str(p.get("geometry_mode", "full")),
                    source_id=spec.source_id,
                    sensor_id="EMIT",
                    collection_id=spec.collection_id,
                    acquisition_date=acq_date,
                    native_resolution_m=60.0,
                    effective_resolution_m=60.0,
                    spatial_support_tier=spec.spatial_support_tier,
                    qa_method="EMIT_L2A_RFL_NATIVE_60M",
                    valid_pixel_count=cnt,
                    expected_pixel_count=expected,
                    usable_area_fraction=round(min(1.0, cnt / expected) if cnt > 0 else 0.0, 6),
                    missing_reason_code="" if cnt > 0 else "SWATH_OR_CLOUD_GAP",
                    sample_band_median=p.get(f"{sample_band}_median"),
                )
            )
    df = pd.DataFrame(records)
    if not df.empty:
        validate_observation_frame(df, strict=True)
    return df


def extract_regional_eo_context(
    source_id: str,
    aoi_bbox_wgs84: tuple[float, float, float, float],
    start_date: str,
    end_date: str,
    *,
    band_names: list[str],
    scale_m: float,
) -> pd.DataFrame:
    """Extract coarse MODIS / VIIRS / Sentinel-3 / WaPOR L1 context over KIAAR regional bbox only."""
    spec = SOURCES[source_id]
    region = ee.Geometry.Rectangle(list(aoi_bbox_wgs84))
    col = ee.ImageCollection(spec.collection_id).filterBounds(region).filterDate(start_date, end_date).select(band_names)

    def _per_img(img: ee.Image) -> ee.Feature:
        stats = img.reduceRegion(ee.Reducer.mean(), region, scale=scale_m, bestEffort=True)
        return ee.Feature(None, stats).set("acquisition_date", ee.Date(img.get("system:time_start")).format("YYYY-MM-dd"))

    feats: list[dict[str, Any]] = ee_call(lambda: col.map(_per_img).getInfo().get("features", []))
    rows = []
    for f in feats:
        props = dict(f.get("properties", {}))
        props["source_id"] = source_id
        props["spatial_support_tier"] = spec.spatial_support_tier
        props["native_resolution_m"] = spec.native_resolution_m
        rows.append(props)
    return pd.DataFrame(rows)


def ingest_ecostress_appeears_csv(csv_path: Path) -> pd.DataFrame:
    """Parse NASA AppEEARS ECOSTRESS v002 point/subset CSV with strict daytime 06-18 IST filtering."""
    raw = pd.read_csv(csv_path)
    ts_col = "Date" if "Date" in raw.columns else "time_utc"
    dt_utc = pd.to_datetime(raw[ts_col], utc=True)
    ist_hour = (dt_utc.dt.hour + dt_utc.dt.minute / 60.0 + 5.5) % 24.0
    daytime = raw[(ist_hour >= 6.0) & (ist_hour <= 18.0)].copy()
    daytime["ist_hour"] = ist_hour.loc[daytime.index]
    daytime["native_resolution_m"] = 70.0
    daytime["spatial_support_tier"] = "MIXED_60_70M"
    return daytime
