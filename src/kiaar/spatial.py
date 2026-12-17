"""Provisional plot geometry loading and affine raster pixel-quality diagnostics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import geopandas as gpd
import pandas as pd
import pyproj
from shapely import force_2d
from shapely.geometry import box

from .config import ProjectConfig

# Verified unresolved plot anomalies flagged strictly as provisional diagnostics.
PROVISIONAL_CONFLICTS: dict[str, str] = {
    "bisnal_008": "SHARES_ORIG_NAME_BE8_WITH_bisnal_009;CC_10021807",
    "bisnal_009": "SHARES_ORIG_NAME_BE8_WITH_bisnal_008;ABSENT_FROM_CLEANED_SHP_AND_CC_CSV",
    "nagaral_006": "NH4_SOURCE_DUPLICATED_IN_RAW_AND_CC_CSV;DEDUPED_GEOM_IN_PLOTS_MASTER",
    "nagaral_039": "NA2_ATTR_AREA_0.35_VS_GEOM_0.3734HA_0.9227AC",
}


@dataclass(frozen=True)
class AffineGridSpec:
    """Actual raster grid CRS and 6-parameter GDAL/GEE affine definition."""

    grid_id: str
    sensor_group: str
    crs_proj4_or_epsg: str
    x0: float
    y0: float
    dx: float
    dy: float  # negative for north-up grids
    native_res_m: float
    effective_res_m: float
    origin_verified: bool
    spatial_support_tier: str


# Production GEE grids observed over KIAAR plus documented nominal grids for external sensors.
KNOWN_RASTER_GRIDS: dict[str, AffineGridSpec] = {
    "LISS4_5_8M": AffineGridSpec(
        "LISS4_5_8M", "Resourcesat-2/2A LISS-4", "EPSG:32643", 499980.0, 1900020.0, 5.8, -5.8, 5.8, 5.8, False, "PLOT_5_8M"
    ),
    "NISAR_GCOV_10M": AffineGridSpec(
        "NISAR_GCOV_10M", "NISAR L-band GCOV", "EPSG:32643", 499980.0, 1900020.0, 10.0, -10.0, 10.0, 10.0, False, "PLOT_10M"
    ),
    "S2_VNIR_10M": AffineGridSpec(
        "S2_VNIR_10M", "Sentinel-2 VNIR", "EPSG:32643", 399960.0, 1900020.0, 10.0, -10.0, 10.0, 10.0, True, "PLOT_10M"
    ),
    "S1_GRD_10M": AffineGridSpec(
        "S1_GRD_10M", "Sentinel-1 IW GRD", "EPSG:32643", 245925.24004231062, 1864892.1325449497, 10.00975, -10.00975, 10.0, 21.0, True, "PLOT_20M"
    ),
    "S2_RE_SWIR_20M": AffineGridSpec(
        "S2_RE_SWIR_20M", "Sentinel-2 Red-Edge & SWIR", "EPSG:32643", 499980.0, 1900020.0, 20.0, -20.0, 20.0, 20.0, True, "PLOT_20M"
    ),
    "LISS3_23_5M": AffineGridSpec(
        "LISS3_23_5M", "Resourcesat-2/2A LISS-3", "EPSG:32643", 499980.0, 1900020.0, 23.5, -23.5, 23.5, 23.5, False, "PLOT_20M"
    ),
    "EOS04_MRS_24M": AffineGridSpec(
        "EOS04_MRS_24M", "EOS-04 MRS", "EPSG:32643", 499980.0, 1900020.0, 24.0, -24.0, 24.0, 24.0, False, "PLOT_20M"
    ),
    "LANDSAT_OLI_30M": AffineGridSpec(
        "LANDSAT_OLI_30M", "Landsat C2 L2 Optical", "EPSG:32643", 318585.0, 1867515.0, 30.0, -30.0, 30.0, 30.0, True, "PLOT_MIXED_30M"
    ),
    "HLS_30M": AffineGridSpec(
        "HLS_30M", "NASA HLS L30/S30 v2.0", "EPSG:32643", 399960.0, 1900020.0, 30.0, -30.0, 30.0, 30.0, True, "PLOT_MIXED_30M"
    ),
    "OPERA_RTC_S1_30M": AffineGridSpec(
        "OPERA_RTC_S1_30M", "OPERA RTC-S1 L2", "EPSG:32643", 486000.0, 1840350.0, 30.0, -30.0, 30.0, 30.0, True, "PLOT_MIXED_30M"
    ),
    "EMIT_60M": AffineGridSpec(
        "EMIT_60M", "NASA EMIT L2A RFL", "EPSG:4326", 74.5284992416764, 16.6641082909213, 0.000542232520256367, -0.000542232520256367, 60.0, 60.0, True, "MIXED_60_70M"
    ),
    "ECOSTRESS_70M": AffineGridSpec(
        "ECOSTRESS_70M", "NASA ECOSTRESS v002", "EPSG:32643", 499980.0, 1900020.0, 70.0, -70.0, 70.0, 70.0, False, "MIXED_60_70M"
    ),
    "LANDSAT_TIR_100M_NATIVE": AffineGridSpec(
        "LANDSAT_TIR_100M_NATIVE", "Landsat 8/9 TIRS Native Footprint", "EPSG:32643", 318585.0, 1867515.0, 100.0, -100.0, 100.0, 100.0, True, "COARSE_100M_TIR"
    ),
    "MODIS_250M": AffineGridSpec(
        "MODIS_250M",
        "MODIS 250m Sinusoidal",
        "+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +a=6371007.181 +b=6371007.181 +units=m +no_defs",
        -20015109.354,
        10007554.677003,
        231.65635826395825,
        -231.65635826395834,
        231.66,
        250.0,
        True,
        "REGIONAL_250M_1KM",
    ),
}


def load_provisional_plots(
    config: ProjectConfig | None = None,
    *,
    geometry_mode: Literal["full", "interior_5m"] = "full",
) -> gpd.GeoDataFrame:
    """Load all 80 existing polygons provisionally without modifying boundary files.

    Replaces third axis with 2D geometry, retains exact plot count (80), attaches
    provisional identifiers and conflict flags, and optionally applies an in-memory
    -5 m interior sensitivity buffer.
    """
    cfg = config or ProjectConfig()
    source_path = cfg.plots_gpkg_path if cfg.plots_gpkg_path.exists() else cfg.plots_geojson_path
    gdf = gpd.read_file(source_path).to_crs(cfg.metric_crs).copy()
    gdf["geometry"] = gdf.geometry.apply(lambda geom: force_2d(geom) if geom is not None else geom)
    gdf["geometry"] = gdf.geometry.apply(lambda geom: geom if geom.is_valid else geom.buffer(0))

    gdf["provisional_plot_id"] = gdf["plot_id"].astype(str)
    gdf["provisional_status"] = "PROVISIONAL_UNRECONCILED"
    gdf["conflict_flag"] = gdf["provisional_plot_id"].map(PROVISIONAL_CONFLICTS).fillna("")
    gdf["full_area_ha"] = gdf.geometry.area / 10_000.0
    gdf["geometry_mode"] = geometry_mode

    if geometry_mode == "interior_5m":
        gdf["geometry"] = gdf.geometry.buffer(cfg.interior_buffer_m)
    gdf["active_area_ha"] = gdf.geometry.area / 10_000.0
    return gdf


def compute_affine_pixel_quality(
    plots_gdf: gpd.GeoDataFrame,
    grid: AffineGridSpec,
) -> pd.DataFrame:
    """Compute exact affine raster pixel overlap metrics for every plot polygon."""
    target_crs = pyproj.CRS.from_user_input(grid.crs_proj4_or_epsg)
    work = plots_gdf.to_crs(target_crs) if plots_gdf.crs != target_crs else plots_gdf

    step_y = abs(grid.dy)
    records: list[dict[str, object]] = []
    for idx, row in work.iterrows():
        poly = row.geometry
        plot_id = str(row.get("provisional_plot_id", row.get("plot_id", idx)))
        geom_mode = str(row.get("geometry_mode", "full"))

        if poly is None or poly.is_empty or poly.area <= 0.0:
            records.append(
                {
                    "provisional_plot_id": plot_id,
                    "grid_id": grid.grid_id,
                    "geometry_mode": geom_mode,
                    "n_intersect": 0,
                    "n_center_in": 0,
                    "n_sub_50": 0,
                    "n_pure_90": 0,
                    "usable_area_frac_center": 0.0,
                    "usable_area_frac_sub50": 0.0,
                    "max_pixel_purity": 0.0,
                    "native_res_m": grid.native_res_m,
                    "effective_res_m": grid.effective_res_m,
                    "spatial_support_tier": grid.spatial_support_tier,
                }
            )
            continue

        minx, miny, maxx, maxy = poly.bounds
        i0 = int(math.floor((minx - grid.x0) / grid.dx)) - 1
        i1 = int(math.ceil((maxx - grid.x0) / grid.dx)) + 1
        j0 = int(math.floor((grid.y0 - maxy) / step_y)) - 1
        j1 = int(math.ceil((grid.y0 - miny) / step_y)) + 1

        n_int = n_cen = n_50 = n_90 = 0
        sum_cen_ov = sum_sub50_ov = max_purity = 0.0
        poly_area = poly.area

        for ii in range(i0, i1 + 1):
            cx0 = grid.x0 + ii * grid.dx
            cx1 = cx0 + grid.dx
            for jj in range(j0, j1 + 1):
                cy1 = grid.y0 - jj * step_y
                cy0 = cy1 - step_y
                cell = box(cx0, cy0, cx1, cy1)
                if not cell.intersects(poly):
                    continue
                overlap = cell.intersection(poly).area
                if overlap <= 1e-12:
                    continue
                purity = overlap / cell.area
                if purity > max_purity:
                    max_purity = purity
                n_int += 1
                if poly.contains(cell.centroid):
                    n_cen += 1
                    sum_cen_ov += overlap
                if purity >= 0.50:
                    n_50 += 1
                    sum_sub50_ov += overlap
                if purity >= 0.90:
                    n_90 += 1

        records.append(
            {
                "provisional_plot_id": plot_id,
                "grid_id": grid.grid_id,
                "geometry_mode": geom_mode,
                "n_intersect": n_int,
                "n_center_in": n_cen,
                "n_sub_50": n_50,
                "n_pure_90": n_90,
                "usable_area_frac_center": round(sum_cen_ov / poly_area, 6),
                "usable_area_frac_sub50": round(sum_sub50_ov / poly_area, 6),
                "max_pixel_purity": round(max_purity, 6),
                "native_res_m": grid.native_res_m,
                "effective_res_m": grid.effective_res_m,
                "spatial_support_tier": grid.spatial_support_tier,
            }
        )

    return pd.DataFrame(records)
