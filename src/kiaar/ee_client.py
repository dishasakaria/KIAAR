"""Reusable Earth Engine initialization, retry wrappers, and 2D FeatureCollection helpers."""

from __future__ import annotations

import logging
import time
from typing import Callable, Iterable, TypeVar

import ee
import geopandas as gpd
from shapely import force_2d

from .config import ProjectConfig

T = TypeVar("T")
logger = logging.getLogger(__name__)


def initialize_ee(config: ProjectConfig | None = None, *, opt_url: str | None = None) -> str:
    """Initialize Google Earth Engine for the configured cloud project."""
    cfg = config or ProjectConfig()
    kwargs: dict[str, str] = {"project": cfg.gee_project}
    if opt_url:
        kwargs["opt_url"] = opt_url
    ee.Initialize(**kwargs)
    return cfg.gee_project


def ee_call(fn: Callable[[], T], *, max_attempts: int = 4, base_delay_s: float = 2.0) -> T:
    """Execute a synchronous Earth Engine RPC with bounded exponential backoff."""
    last_err: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            last_err = exc
            if attempt == max_attempts:
                break
            sleep_s = base_delay_s * (2 ** (attempt - 1))
            logger.warning("EE RPC retry %d/%d after %.1fs (%s)", attempt, max_attempts, sleep_s, type(exc).__name__)
            time.sleep(sleep_s)
    raise RuntimeError(f"Earth Engine request failed after {max_attempts} attempts") from last_err


def gdf_to_ee_feature_collection(
    gdf: gpd.GeoDataFrame,
    *,
    id_col: str = "provisional_plot_id",
    extra_cols: Iterable[str] = ("village", "geometry_mode"),
) -> ee.FeatureCollection:
    """Convert a GeoDataFrame to an Earth Engine FeatureCollection with strict 2D geometry."""
    wgs84 = gdf.to_crs(4326)
    features: list[ee.Feature] = []
    extra_list = [col for col in extra_cols if col in wgs84.columns]
    for _, row in wgs84.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        geom_2d = force_2d(geom)
        if not geom_2d.is_valid:
            geom_2d = geom_2d.buffer(0)
        props: dict[str, str] = {id_col: str(row[id_col])}
        for col in extra_list:
            props[col] = "" if row[col] is None else str(row[col])
        features.append(ee.Feature(ee.Geometry(geom_2d.__geo_interface__), props))
    return ee.FeatureCollection(features)


def iter_date_windows(start_date: str, end_date: str, *, months_per_chunk: int = 2) -> list[tuple[str, str]]:
    """Split a [start_date, end_date) horizon into manageable chunk tuples for GEE RPCs."""
    import pandas as pd

    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    if start >= end:
        return []
    windows: list[tuple[str, str]] = []
    cur = start
    while cur < end:
        nxt = min(cur + pd.DateOffset(months=months_per_chunk), end)
        windows.append((cur.strftime("%Y-%m-%d"), nxt.strftime("%Y-%m-%d")))
        cur = nxt
    return windows


def reduce_image_over_plots(
    image: ee.Image,
    fc: ee.FeatureCollection,
    *,
    scale_m: float,
    tile_scale: int = 2,
    stats: str = "mean_median_std_count",
) -> list[dict]:
    """Run a multi-statistic server-side reduction at exact native pixel scale."""
    if stats == "mean_median_std_count":
        reducer = (
            ee.Reducer.mean()
            .combine(ee.Reducer.median(), sharedInputs=True)
            .combine(ee.Reducer.stdDev(), sharedInputs=True)
            .combine(ee.Reducer.count(), sharedInputs=True)
        )
    elif stats == "count":
        reducer = ee.Reducer.count()
    elif stats == "first":
        reducer = ee.Reducer.first()
    else:
        raise ValueError(f"Unsupported stats mode: {stats}")

    def _run() -> list[dict]:
        fc_out = image.reduceRegions(
            collection=fc,
            reducer=reducer,
            scale=scale_m,
            tileScale=tile_scale,
        )
        return fc_out.getInfo().get("features", [])

    return ee_call(_run)
