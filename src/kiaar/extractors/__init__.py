"""Reusable per-domain satellite, climate, soil, and telemetry extractors."""

from .optical import build_hls_collection, build_landsat_sr_collection, build_s2_l2a_collection, extract_s2_l2a_scenes
from .sar import extract_s1_grd_passes, extract_opera_rtc_passes
from .thermal_hyper import extract_emit_snapshots, extract_landsat_thermal_scenes, extract_regional_eo_context
from .weather_soil import extract_chirps_v3, extract_era5_land_daily, extract_openmeteo_ifs, extract_static_terrain_and_soil

__all__ = [
    "build_s2_l2a_collection",
    "extract_s2_l2a_scenes",
    "build_landsat_sr_collection",
    "build_hls_collection",
    "extract_s1_grd_passes",
    "extract_opera_rtc_passes",
    "extract_landsat_thermal_scenes",
    "extract_emit_snapshots",
    "extract_regional_eo_context",
    "extract_era5_land_daily",
    "extract_openmeteo_ifs",
    "extract_chirps_v3",
    "extract_static_terrain_and_soil",
]
