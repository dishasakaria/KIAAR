from pathlib import Path

import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parent
PROC = BASE / "data" / "processed"

THERMAL = PROC / "landsat_thermal_enhanced.csv"
S1_WEEKLY = PROC / "sentinel1_plot_weekly.csv"

OUT = PROC / "disha_s1_thermal_aligned_final.csv"


# ============================================================
# LOAD
# ============================================================

print("Loading Landsat thermal data...")
thermal = pd.read_csv(
    THERMAL,
    low_memory=False
)

print("Loading Sentinel-1 weekly data...")
s1 = pd.read_csv(
    S1_WEEKLY,
    low_memory=False
)

thermal["plot_id"] = (
    thermal["plot_id"].astype(str).str.strip()
)

s1["plot_id"] = (
    s1["plot_id"].astype(str).str.strip()
)

thermal["thermal_date"] = pd.to_datetime(
    thermal["acquisition_date"],
    errors="coerce"
)

s1["sar_date"] = pd.to_datetime(
    s1["week_end"],
    errors="coerce"
)


# ============================================================
# NUMERIC COLUMNS
# ============================================================

numeric_cols = [
    "vv_mean_db",
    "vv_median_db",
    "vh_mean_db",
    "vh_median_db",
    "vv_vh_ratio_mean_db",
    "vv_vh_ratio_median_db",
    "scene_count",
    "valid_pixel_count",
]

for c in numeric_cols:
    if c in s1.columns:
        s1[c] = pd.to_numeric(
            s1[c],
            errors="coerce"
        )


# ============================================================
# ROBUST PLOT-SPECIFIC VV BASELINE
# ============================================================

def mad(series):
    x = series.dropna()

    if len(x) == 0:
        return np.nan

    med = x.median()

    return np.median(
        np.abs(x - med)
    )


baseline = (
    s1.groupby("plot_id")["vv_mean_db"]
    .agg(
        sar_vv_median="median",
        sar_vv_mad=mad
    )
    .reset_index()
)

s1 = s1.merge(
    baseline,
    on="plot_id",
    how="left"
)

s1["sar_vv_robust_z"] = np.nan

mask = (
    s1["vv_mean_db"].notna()
    & s1["sar_vv_mad"].notna()
    & (s1["sar_vv_mad"] > 0)
)

s1.loc[mask, "sar_vv_robust_z"] = (
    s1.loc[mask, "vv_mean_db"]
    - s1.loc[mask, "sar_vv_median"]
) / (
    1.4826
    * s1.loc[mask, "sar_vv_mad"]
)


# ============================================================
# SAR TABLE USED FOR ALL AS-OF MATCHES
# ============================================================

sar_base = s1[
    [
        "plot_id",
        "sar_date",
        "vv_mean_db",
        "vh_mean_db",
        "vv_vh_ratio_mean_db",
        "sar_vv_robust_z",
        "scene_count",
        "valid_pixel_count",
    ]
].copy()

sar_base = sar_base.rename(
    columns={
        "vv_mean_db": "sar_vv",
        "vh_mean_db": "sar_vh",
        "vv_vh_ratio_mean_db":
            "sar_vv_vh_ratio",
        "scene_count":
            "sar_scene_count",
        "valid_pixel_count":
            "sar_valid_pixel_count",
    }
)


# ============================================================
# HELPER: PREVIOUS SAR OBSERVATION
# ============================================================

def asof_previous(target_df):

    result_parts = []

    for plot_id, target_plot in target_df.groupby(
        "plot_id",
        sort=False
    ):

        target_plot = target_plot.sort_values(
            "target_date"
        ).copy()

        sar_plot = sar_base[
            sar_base["plot_id"] == plot_id
        ].copy()

        sar_plot = sar_plot.sort_values(
            "sar_date"
        )

        if sar_plot.empty:

            for c in sar_base.columns:

                if c not in ["plot_id"]:
                    target_plot[c] = np.nan

            result_parts.append(
                target_plot
            )

            continue

        sar_right = sar_plot.drop(
            columns=["plot_id"]
        ).copy()

        merged = pd.merge_asof(
            target_plot,
            sar_right,
            left_on="target_date",
            right_on="sar_date",
            direction="backward",
            allow_exact_matches=True,
        )

        merged["plot_id"] = plot_id

        result_parts.append(
            merged
        )

    if not result_parts:
        return target_df.iloc[0:0].copy()

    return pd.concat(
        result_parts,
        ignore_index=True
    )


# ============================================================
# 1. MOST RECENT SAR BEFORE THERMAL
# ============================================================

recent_target = thermal[
    [
        "plot_id",
        "thermal_date",
    ]
].copy()

recent_target["target_date"] = (
    recent_target["thermal_date"]
)

recent = asof_previous(
    recent_target
)

recent = recent.rename(
    columns={
        "sar_date":
            "sar_date_recent",
        "sar_vv":
            "sar_vv_recent",
        "sar_vh":
            "sar_vh_recent",
        "sar_vv_vh_ratio":
            "sar_vv_vh_ratio_recent",
        "sar_vv_robust_z":
            "sar_vv_robust_z",
        "sar_scene_count":
            "sar_scene_count_recent",
        "sar_valid_pixel_count":
            "sar_valid_pixel_count_recent",
    }
)

recent = recent[
    [
        "plot_id",
        "thermal_date",
        "sar_date_recent",
        "sar_vv_recent",
        "sar_vh_recent",
        "sar_vv_vh_ratio_recent",
        "sar_vv_robust_z",
        "sar_scene_count_recent",
        "sar_valid_pixel_count_recent",
    ]
]


# ============================================================
# 2. TRUE ~7-DAY LOOKBACK
# ============================================================

lag7 = thermal[
    [
        "plot_id",
        "thermal_date",
    ]
].copy()

lag7["target_date"] = (
    lag7["thermal_date"]
    - pd.Timedelta(days=7)
)

lag7 = asof_previous(
    lag7
)

lag7 = lag7.rename(
    columns={
        "sar_date":
            "sar_date_lag7",
        "sar_vv":
            "sar_vv_lag7",
        "sar_vh":
            "sar_vh_lag7",
        "sar_vv_vh_ratio":
            "sar_vv_vh_ratio_lag7",
    }
)

lag7["lag7_gap_days"] = (
    lag7["target_date"]
    - lag7["sar_date_lag7"]
).dt.total_seconds() / 86400.0


# Only accept a lag observation reasonably close
# to the intended 7-day reference date.
lag7.loc[
    lag7["lag7_gap_days"] > 14,
    [
        "sar_date_lag7",
        "sar_vv_lag7",
        "sar_vh_lag7",
        "sar_vv_vh_ratio_lag7",
    ]
] = np.nan


# ============================================================
# 3. TRUE ~28-DAY LOOKBACK
# ============================================================

lag28 = thermal[
    [
        "plot_id",
        "thermal_date",
    ]
].copy()

lag28["target_date"] = (
    lag28["thermal_date"]
    - pd.Timedelta(days=28)
)

lag28 = asof_previous(
    lag28
)

lag28 = lag28.rename(
    columns={
        "sar_date":
            "sar_date_lag28",
        "sar_vv":
            "sar_vv_lag28",
        "sar_vh":
            "sar_vh_lag28",
        "sar_vv_vh_ratio":
            "sar_vv_vh_ratio_lag28",
    }
)

lag28["lag28_gap_days"] = (
    lag28["target_date"]
    - lag28["sar_date_lag28"]
).dt.total_seconds() / 86400.0


# Accept up to roughly 14 days away from
# the intended 28-day reference.
lag28.loc[
    lag28["lag28_gap_days"] > 14,
    [
        "sar_date_lag28",
        "sar_vv_lag28",
        "sar_vh_lag28",
        "sar_vv_vh_ratio_lag28",
    ]
] = np.nan


# ============================================================
# MERGE EVERYTHING
# ============================================================

aligned = thermal.copy()

aligned = aligned.merge(
    recent,
    on=["plot_id", "thermal_date"],
    how="left",
    validate="one_to_one"
)

aligned = aligned.merge(
    lag7[
        [
            "plot_id",
            "thermal_date",
            "sar_date_lag7",
            "sar_vv_lag7",
            "sar_vh_lag7",
            "sar_vv_vh_ratio_lag7",
            "lag7_gap_days",
        ]
    ],
    on=["plot_id", "thermal_date"],
    how="left",
    validate="one_to_one"
)

aligned = aligned.merge(
    lag28[
        [
            "plot_id",
            "thermal_date",
            "sar_date_lag28",
            "sar_vv_lag28",
            "sar_vh_lag28",
            "sar_vv_vh_ratio_lag28",
            "lag28_gap_days",
        ]
    ],
    on=["plot_id", "thermal_date"],
    how="left",
    validate="one_to_one"
)


# ============================================================
# TRUE CHANGES
# ============================================================

aligned["sar_vv_change_7d_actual"] = (
    aligned["sar_vv_recent"]
    - aligned["sar_vv_lag7"]
)

aligned["sar_vv_change_28d_actual"] = (
    aligned["sar_vv_recent"]
    - aligned["sar_vv_lag28"]
)

aligned["sar_vh_change_7d_actual"] = (
    aligned["sar_vh_recent"]
    - aligned["sar_vh_lag7"]
)

aligned["sar_vh_change_28d_actual"] = (
    aligned["sar_vh_recent"]
    - aligned["sar_vh_lag28"]
)


# ============================================================
# FRESHNESS
# ============================================================

aligned["days_since_sar"] = (
    aligned["thermal_date"]
    - aligned["sar_date_recent"]
).dt.total_seconds() / 86400.0


def freshness(days):

    if pd.isna(days):
        return "NO_SAR"

    if days <= 3:
        return "VERY_RECENT"

    if days <= 7:
        return "RECENT"

    if days <= 14:
        return "OLDER"

    return "STALE"


aligned["sar_freshness"] = (
    aligned["days_since_sar"]
    .apply(freshness)
)


# ============================================================
# FINAL SORT
# ============================================================

aligned = aligned.sort_values(
    ["plot_id", "thermal_date"]
).reset_index(drop=True)


# ============================================================
# SAVE
# ============================================================

aligned.to_csv(
    OUT,
    index=False
)


# ============================================================
# REPORT
# ============================================================

print()
print("=== FINAL SAR FEATURE ALIGNMENT ===")

print(
    "Thermal observations:",
    len(aligned)
)

print(
    "Plots:",
    aligned["plot_id"].nunique()
)

print(
    "Recent SAR available:",
    aligned["sar_date_recent"].notna().sum()
)

print(
    "\nDays since recent SAR:"
)

print(
    aligned["days_since_sar"].describe()
    .to_string()
)

print(
    "\n7-day actual-change availability:",
    aligned["sar_vv_change_7d_actual"].notna().sum()
)

print(
    "28-day actual-change availability:",
    aligned["sar_vv_change_28d_actual"].notna().sum()
)

print(
    "\nFreshness:"
)

print(
    aligned["sar_freshness"]
    .value_counts()
    .to_string()
)

print()
print("Output:")
print(OUT)