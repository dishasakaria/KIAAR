"""Optical satellite collection builders and scene-level extractors (S2, Landsat 5-9, HLS, Dynamic World)."""

from __future__ import annotations

import logging
from typing import Any

import ee
import geopandas as gpd
import pandas as pd

from ..config import ProjectConfig
from ..ee_client import ee_call, gdf_to_ee_feature_collection, iter_date_windows, reduce_image_over_plots
from ..provenance import build_provenance_record, validate_observation_frame
from ..sources import SOURCES

logger = logging.getLogger(__name__)

S2_BANDS_10M: tuple[str, ...] = ("B2", "B3", "B4", "B8")
S2_BANDS_20M: tuple[str, ...] = ("B5", "B6", "B7", "B8A", "B11", "B12")
S2_ALL_SPECTRAL: tuple[str, ...] = S2_BANDS_10M + S2_BANDS_20M


def build_s2_l2a_collection(
    region: ee.Geometry,
    start_date: str,
    end_date: str,
    *,
    cs_cdf_threshold: float = 0.65,
    apply_scl_mask: bool = True,
) -> ee.ImageCollection:
    """Build QA-masked Sentinel-2 L2A SR Harmonized collection (scale [0, 1]).

    Applies Cloud Score+ (`cs_cdf >= threshold`), optional SCL cloud/shadow/cirrus
    exclusion, and valid B8A/B9 swath intersection, without mixing 10 m and 20 m reductions.
    """
    s2 = ee.ImageCollection(SOURCES["S2_L2A"].collection_id).filterBounds(region).filterDate(start_date, end_date)
    cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED").filterBounds(region).filterDate(start_date, end_date)
    joined = s2.linkCollection(cs, ["cs_cdf", "cs"])

    def _prepare(img: ee.Image) -> ee.Image:
        footprint_ok = img.select("B8A").mask().And(img.select("B9").mask())
        mask = img.select("cs_cdf").gte(cs_cdf_threshold).And(footprint_ok)
        if apply_scl_mask:
            scl = img.select("SCL")
            scl_ok = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10))
            mask = mask.And(scl_ok)
        scaled = img.select(list(S2_ALL_SPECTRAL)).multiply(SOURCES["S2_L2A"].scale_factor)
        return scaled.addBands(img.select(["cs_cdf", "cs"])).updateMask(mask).copyProperties(img, img.propertyNames())

    return joined.map(_prepare)


def build_landsat_sr_collection(
    source_id: str,
    region: ee.Geometry,
    start_date: str,
    end_date: str,
) -> ee.ImageCollection:
    """Build QA-masked Landsat 5/7/8/9 Collection 2 Level-2 SR collection in [0, 1] scale."""
    spec = SOURCES[source_id]
    col = ee.ImageCollection(spec.collection_id).filterBounds(region).filterDate(start_date, end_date)
    sr_bands = [b for b in spec.nominal_bands if b.startswith("SR_")]

    def _prepare(img: ee.Image) -> ee.Image:
        qa = img.select("QA_PIXEL")
        clear = (
            qa.bitwiseAnd(1 << 1)
            .eq(0)
            .And(qa.bitwiseAnd(1 << 2).eq(0))
            .And(qa.bitwiseAnd(1 << 3).eq(0))
            .And(qa.bitwiseAnd(1 << 4).eq(0))
            .And(img.select("QA_RADSAT").eq(0))
        )
        scaled = img.select(sr_bands).multiply(spec.scale_factor).add(spec.offset)
        return scaled.updateMask(clear).copyProperties(img, img.propertyNames())

    return col.map(_prepare)


def build_hls_collection(
    source_id: str,
    region: ee.Geometry,
    start_date: str,
    end_date: str,
) -> ee.ImageCollection:
    """Build Fmask-screened NASA HLS v2.0 (L30 or S30) NBAR surface reflectance collection."""
    spec = SOURCES[source_id]
    col = ee.ImageCollection(spec.collection_id).filterBounds(region).filterDate(start_date, end_date)
    spectral = [b for b in spec.nominal_bands if b not in ("Fmask", "SZA", "VZA")]

    def _prepare(img: ee.Image) -> ee.Image:
        fmask = img.select("Fmask")
        clear = fmask.bitwiseAnd(30).eq(0)
        return img.select(spectral).updateMask(clear).copyProperties(img, img.propertyNames())

    return col.map(_prepare)


def extract_s2_l2a_scenes(
    plots_gdf: gpd.GeoDataFrame,
    start_date: str,
    end_date: str,
    *,
    cs_cdf_threshold: float = 0.65,
    max_scenes_per_window: int | None = None,
    config: ProjectConfig | None = None,
) -> pd.DataFrame:
    """Extract split 10 m VNIR and 20 m Red-Edge/SWIR Sentinel-2 L2A plot observations.

    Reduces 10 m bands strictly at 10 m scale and 20 m bands strictly at 20 m scale so
    pixel counts reflect true sensor sampling resolution. Caller must initialize EE.
    """
    cfg = config or ProjectConfig()
    fc = gdf_to_ee_feature_collection(plots_gdf)
    region = fc.geometry()
    spec = SOURCES["S2_L2A"]
    records: list[dict[str, Any]] = []

    for w_start, w_end in iter_date_windows(start_date, end_date, months_per_chunk=2):
        col = build_s2_l2a_collection(region, w_start, w_end, cs_cdf_threshold=cs_cdf_threshold)
        img_ids: list[str] = ee_call(lambda: col.aggregate_array("system:index").getInfo())
        if max_scenes_per_window is not None:
            img_ids = img_ids[:max_scenes_per_window]

        for img_idx in img_ids:
            img = col.filter(ee.Filter.eq("system:index", img_idx)).first()
            props: dict[str, Any] = ee_call(lambda: img.toDictionary(["system:time_start", "SPACECRAFT_NAME", "MGRS_TILE", "PROCESSING_BASELINE"]).getInfo())
            acq_ms = props["system:time_start"]
            acq_date = pd.to_datetime(acq_ms, unit="ms", utc=True).strftime("%Y-%m-%d")
            spacecraft = str(props.get("SPACECRAFT_NAME", "S2"))
            mgrs_tile = str(props.get("MGRS_TILE", ""))

            res_10 = reduce_image_over_plots(img.select(list(S2_BANDS_10M) + ["cs_cdf"]), fc, scale_m=10.0)
            res_20 = reduce_image_over_plots(img.select(list(S2_BANDS_20M)), fc, scale_m=20.0)
            by_plot_20 = {f["properties"]["provisional_plot_id"]: f["properties"] for f in res_20}

            for feat in res_10:
                p10 = feat["properties"]
                pid = str(p10["provisional_plot_id"])
                p20 = by_plot_20.get(pid, {})
                cnt_10 = int(p10.get("B4_count") or 0)
                cnt_20 = int(p20.get("B5_count") or 0)
                area_m2 = float(plots_gdf.loc[plots_gdf["provisional_plot_id"] == pid, "active_area_ha"].iloc[0]) * 10_000.0
                expected_10 = max(1, round(area_m2 / 100.0))
                uaf = min(1.0, cnt_10 / expected_10) if cnt_10 > 0 else 0.0

                row = build_provenance_record(
                    provisional_plot_id=pid,
                    provisional_status="PROVISIONAL_UNRECONCILED",
                    geometry_mode=str(p10.get("geometry_mode", "full")),
                    source_id=spec.source_id,
                    sensor_id=spacecraft,
                    collection_id=spec.collection_id,
                    acquisition_date=acq_date,
                    native_resolution_m=10.0,
                    effective_resolution_m=10.0,
                    spatial_support_tier=spec.spatial_support_tier,
                    qa_method=f"CS+_cdf>={cs_cdf_threshold}+SCL",
                    valid_pixel_count=cnt_10,
                    expected_pixel_count=expected_10,
                    usable_area_fraction=round(uaf, 6),
                    missing_reason_code="" if cnt_10 > 0 else "CLOUD_OR_MASKED",
                    mgrs_tile=mgrs_tile,
                    valid_pixel_count_20m=cnt_20,
                    cs_cdf_mean=p10.get("cs_cdf_mean"),
                )
                for b in S2_BANDS_10M:
                    row[b] = p10.get(f"{b}_median")
                for b in S2_BANDS_20M:
                    row[b] = p20.get(f"{b}_median")
                records.append(row)

    df = pd.DataFrame(records)
    if not df.empty:
        validate_observation_frame(df, strict=True)
    return df
