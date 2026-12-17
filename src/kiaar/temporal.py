"""Strictly causal (t' < t) temporal derivatives, GDD clocks, and orthogonal climate windows."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_daily_gdd(tmax_c: pd.Series, tmin_c: pd.Series, *, t_base_c: float = 10.0, t_upper_c: float = 40.0) -> pd.Series:
    """Compute bounded daily Growing Degree Days without lookahead."""
    tmin_clip = tmin_c.astype("float64").clip(lower=t_base_c, upper=t_upper_c)
    tmax_clip = tmax_c.astype("float64").clip(lower=t_base_c, upper=t_upper_c)
    tmean = 0.5 * (tmin_clip + tmax_clip)
    return (tmean - t_base_c).clip(lower=0.0)


def compute_orthogonal_climate_blocks(
    df: pd.DataFrame,
    *,
    date_col: str = "date",
    group_col: str = "provisional_plot_id",
    value_cols: tuple[str, ...] = ("precip_mm", "et0_mm", "vpd_kpa"),
) -> pd.DataFrame:
    """Compute non-overlapping antecedent weather windows (0-3d, 4-7d, 8-14d, 15-30d) to limit VIF."""
    work = df.sort_values([group_col, date_col]).copy()
    blocks = ((0, 3), (4, 7), (8, 14), (15, 30))
    grouped = work.groupby(group_col, group_keys=False)

    for col in value_cols:
        if col not in work.columns:
            continue
        for start_lag, end_lag in blocks:
            width = end_lag - start_lag + 1
            agg_name = f"{col}_lag_{start_lag}_{end_lag}d"
            rolled = grouped[col].apply(lambda s: s.shift(start_lag).rolling(width, min_periods=1).sum() if col != "vpd_kpa" else s.shift(start_lag).rolling(width, min_periods=1).mean())
            work[agg_name] = rolled.values
    return work


def compute_causal_robust_z_and_percentile(
    series: pd.Series,
    *,
    min_history: int = 10,
) -> tuple[pd.Series, pd.Series]:
    """Expand strictly over t' < t so the current observation never enters its own baseline."""
    vals = series.astype("float64").to_numpy()
    n = len(vals)
    z_out = np.full(n, np.nan, dtype="float64")
    pct_out = np.full(n, np.nan, dtype="float64")

    for i in range(n):
        cur = vals[i]
        if np.isnan(cur):
            continue
        hist = vals[:i]
        hist = hist[~np.isnan(hist)]
        if len(hist) < min_history:
            continue
        med = np.median(hist)
        mad = np.median(np.abs(hist - med)) * 1.4826
        if mad > 1e-6:
            z_out[i] = (cur - med) / mad
        pct_out[i] = 100.0 * float(np.mean(hist <= cur))

    return (
        pd.Series(z_out, index=series.index, dtype="float64"),
        pd.Series(pct_out, index=series.index, dtype="float64"),
    )


def compute_observation_derivatives(
    df: pd.DataFrame,
    *,
    date_col: str = "acquisition_date",
    group_col: str = "provisional_plot_id",
    value_cols: tuple[str, ...],
    gdd_col: str | None = None,
) -> pd.DataFrame:
    """Compute backward finite-difference rates over valid observations without interpolating gaps."""
    work = df.sort_values([group_col, date_col]).copy()
    work[date_col] = pd.to_datetime(work[date_col])
    grp = work.groupby(group_col, group_keys=False)
    gap_days = grp[date_col].diff().dt.total_seconds() / 86400.0
    work["obs_gap_days"] = gap_days
    d_gdd = grp[gdd_col].diff() if (gdd_col and gdd_col in work.columns) else None

    for col in value_cols:
        if col not in work.columns:
            continue
        delta = grp[col].diff()
        work[f"{col}_delta_prev"] = delta
        work[f"{col}_rate_per_day"] = np.where(gap_days >= 1.0, delta / gap_days, np.nan)
        if d_gdd is not None:
            work[f"{col}_rate_per_gdd"] = np.where(d_gdd >= 25.0, delta / d_gdd, np.nan)

    return work
