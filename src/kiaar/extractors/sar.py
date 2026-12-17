"""SAR extractors enforcing linear-power aggregation and strict orbit stratification."""

from __future__ import annotations

from typing import Any

import ee
import geopandas as gpd
import pandas as pd

from ..config import ProjectConfig
from ..ee_client import ee_call, gdf_to_ee_feature_collection, iter_date_windows, reduce_image_over_plots
from ..provenance import build_provenance_record, validate_observation_frame
from ..sources import SOURCES


def extract_s1_grd_passes(
    plots_gdf: gpd.GeoDataFrame,
    start_date: str,
    end_date: str,
    *,
    relative_orbit: int | None = None,
    max_scenes_per_window: int | None = None,
) -> pd.DataFrame:
    """Extract Sentinel-1 IW GRD in linear sigma0 power prior to polygon reduction.

    Converts VV/VH from dB to linear sigma0 = 10^(dB/10) inside GEE before spatial
    averaging and preserves exact relativeOrbitNumber_start (63 vs 136 at KIAAR).
    """
    fc = gdf_to_ee_feature_collection(plots_gdf)
    region = fc.geometry()
    spec = SOURCES["S1_GRD_DESC"]
    records: list[dict[str, Any]] = []

    for w_start, w_end in iter_date_windows(start_date, end_date, months_per_chunk=3):
        col = (
            ee.ImageCollection(spec.collection_id)
            .filterBounds(region)
            .filterDate(w_start, w_end)
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.eq("orbitProperties_pass", "DESCENDING"))
        )
        if relative_orbit is not None:
            col = col.filter(ee.Filter.eq("relativeOrbitNumber_start", relative_orbit))

        img_ids: list[str] = ee_call(lambda: col.aggregate_array("system:index").getInfo())
        if max_scenes_per_window is not None:
            img_ids = img_ids[:max_scenes_per_window]

        for img_idx in img_ids:
            img = col.filter(ee.Filter.eq("system:index", img_idx)).first()
            meta = ee_call(
                lambda: img.toDictionary(
                    ["system:time_start", "platform_number", "relativeOrbitNumber_start", "orbitProperties_pass"]
                ).getInfo()
            )
            acq_date = pd.to_datetime(meta["system:time_start"], unit="ms", utc=True).strftime("%Y-%m-%d")
            platform = f"S1{meta.get('platform_number', 'A')}"
            rel_orb = int(meta.get("relativeOrbitNumber_start", -1))

            lin_vv = ee.Image(10.0).pow(img.select("VV").divide(10.0)).rename("sigma0_VV")
            lin_vh = ee.Image(10.0).pow(img.select("VH").divide(10.0)).rename("sigma0_VH")
            ang = img.select("angle").rename("incidence_angle")
            stacked = ee.Image.cat([lin_vv, lin_vh, ang])

            feats = reduce_image_over_plots(stacked, fc, scale_m=10.0)
            for feat in feats:
                p = feat["properties"]
                pid = str(p["provisional_plot_id"])
                cnt = int(p.get("sigma0_VV_count") or 0)
                area_m2 = float(plots_gdf.loc[plots_gdf["provisional_plot_id"] == pid, "active_area_ha"].iloc[0]) * 10_000.0
                expected = max(1, round(area_m2 / 100.0))
                records.append(
                    build_provenance_record(
                        provisional_plot_id=pid,
                        provisional_status="PROVISIONAL_UNRECONCILED",
                        geometry_mode=str(p.get("geometry_mode", "full")),
                        source_id=spec.source_id,
                        sensor_id=platform,
                        collection_id=spec.collection_id,
                        acquisition_date=acq_date,
                        native_resolution_m=10.0,
                        effective_resolution_m=spec.effective_resolution_m,
                        spatial_support_tier=spec.spatial_support_tier,
                        qa_method=f"IW_DESC_REL_ORBIT_{rel_orb}_LINEAR_SIGMA0",
                        valid_pixel_count=cnt,
                        expected_pixel_count=expected,
                        usable_area_fraction=round(min(1.0, cnt / expected) if cnt > 0 else 0.0, 6),
                        relative_orbit=rel_orb,
                        orbit_pass=str(meta.get("orbitProperties_pass", "DESCENDING")),
                        sigma0_VV_mean=p.get("sigma0_VV_mean"),
                        sigma0_VV_median=p.get("sigma0_VV_median"),
                        sigma0_VH_mean=p.get("sigma0_VH_mean"),
                        sigma0_VH_median=p.get("sigma0_VH_median"),
                        incidence_angle_deg=p.get("incidence_angle_mean"),
                    )
                )

    df = pd.DataFrame(records)
    if not df.empty:
        validate_observation_frame(df, strict=True)
    return df


def extract_opera_rtc_passes(
    plots_gdf: gpd.GeoDataFrame,
    start_date: str,
    end_date: str,
    *,
    max_scenes_per_window: int | None = None,
) -> pd.DataFrame:
    """Extract NASA OPERA L2 RTC-S1 terrain-flattened linear gamma0 at native 30 m scale."""
    fc = gdf_to_ee_feature_collection(plots_gdf)
    region = fc.geometry()
    spec = SOURCES["OPERA_RTC_S1"]
    records: list[dict[str, Any]] = []

    for w_start, w_end in iter_date_windows(start_date, end_date, months_per_chunk=3):
        col = ee.ImageCollection(spec.collection_id).filterBounds(region).filterDate(w_start, w_end)
        img_ids: list[str] = ee_call(lambda: col.aggregate_array("system:index").getInfo())
        if max_scenes_per_window is not None:
            img_ids = img_ids[:max_scenes_per_window]

        for img_idx in img_ids:
            img = col.filter(ee.Filter.eq("system:index", img_idx)).first()
            meta = ee_call(lambda: img.toDictionary(["system:time_start", "ORBIT_PASS_DIRECTION"]).getInfo())
            acq_date = pd.to_datetime(meta["system:time_start"], unit="ms", utc=True).strftime("%Y-%m-%d")
            clean = img.select(["VV", "VH"], ["gamma0_VV", "gamma0_VH"]).updateMask(img.select("mask").eq(0))
            feats = reduce_image_over_plots(clean, fc, scale_m=30.0)
            for feat in feats:
                p = feat["properties"]
                pid = str(p["provisional_plot_id"])
                cnt = int(p.get("gamma0_VV_count") or 0)
                area_m2 = float(plots_gdf.loc[plots_gdf["provisional_plot_id"] == pid, "active_area_ha"].iloc[0]) * 10_000.0
                expected = max(1, round(area_m2 / 900.0))
                records.append(
                    build_provenance_record(
                        provisional_plot_id=pid,
                        provisional_status="PROVISIONAL_UNRECONCILED",
                        geometry_mode=str(p.get("geometry_mode", "full")),
                        source_id=spec.source_id,
                        sensor_id="S1_OPERA_RTC",
                        collection_id=spec.collection_id,
                        acquisition_date=acq_date,
                        native_resolution_m=30.0,
                        effective_resolution_m=30.0,
                        spatial_support_tier=spec.spatial_support_tier,
                        qa_method="OPERA_RTC_MASK_EQ_0",
                        valid_pixel_count=cnt,
                        expected_pixel_count=expected,
                        usable_area_fraction=round(min(1.0, cnt / expected) if cnt > 0 else 0.0, 6),
                        orbit_pass=str(meta.get("ORBIT_PASS_DIRECTION", "descending")),
                        gamma0_VV_mean=p.get("gamma0_VV_mean"),
                        gamma0_VH_mean=p.get("gamma0_VH_mean"),
                    )
                )

    df = pd.DataFrame(records)
    if not df.empty:
        validate_observation_frame(df, strict=True)
    return df


def verify_nisar_cloud_subset_requirements(config: ProjectConfig | None = None) -> dict[str, Any]:
    """Check readiness for byte-range subsetting NISAR L2 GCOV HDF5 without full ~6.4 GB downloads."""
    cfg = config or ProjectConfig()
    creds = cfg.check_credentials()
    return {
        "source_id": SOURCES["NISAR_L2_GCOV"].source_id,
        "earthdata_auth_ready": creds.earthdata_netrc_present or creds.earthdata_env_present,
        "requires_bbox_subsetting": True,
        "study_bbox_wgs84": cfg.study_bbox_wgs84,
    }
