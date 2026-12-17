from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

BASE = Path(__file__).resolve().parent
PROC = BASE / "data" / "processed"

FEATURES = PROC / "disha_feature_universe.csv"
MASTER = PROC / "master_daily.csv"

OUT_FEATURE = PROC / "disha_temporal_drift_features.csv"
OUT_TARGET = PROC / "disha_temporal_drift_target.csv"


# ============================================================
# LOAD
# ============================================================

print("Loading feature universe...")

df = pd.read_csv(
    FEATURES,
    low_memory=False
)

df["plot_id"] = (
    df["plot_id"]
    .astype(str)
    .str.strip()
)

df["thermal_date"] = pd.to_datetime(
    df["thermal_date"],
    errors="coerce"
)

df["year"] = (
    df["thermal_date"]
    .dt.year
)


# ============================================================
# TARGET
# ============================================================

print("Loading depletion target...")

master = pd.read_csv(
    MASTER,
    low_memory=False,
    usecols=[
        "plot_id",
        "date",
        "depletion_mm",
    ]
)

master["plot_id"] = (
    master["plot_id"]
    .astype(str)
    .str.strip()
)

master["date"] = pd.to_datetime(
    master["date"],
    errors="coerce"
)

master["date_key"] = (
    master["date"]
    .dt.strftime("%Y-%m-%d")
)

df["date_key"] = (
    df["thermal_date"]
    .dt.strftime("%Y-%m-%d")
)

target = (
    master[
        [
            "plot_id",
            "date_key",
            "depletion_mm",
        ]
    ]
    .drop_duplicates(
        ["plot_id", "date_key"]
    )
)

df = df.merge(
    target,
    on=[
        "plot_id",
        "date_key",
    ],
    how="left",
    validate="many_to_one"
)

df = df.dropna(
    subset=[
        "depletion_mm",
        "year",
    ]
).copy()


# ============================================================
# COMPLETE 62 FEATURE LIST
# ============================================================

FEATURE_GROUPS = {

    "optical": [
        "s2_ndvi",
        "s2_ndwi",
        "s2_ndre_b5",
        "s2_ndre_b6",
        "s2_ndre_b7",
        "s2_evi",
        "s2_lai",
    ],

    "thermal": [
        "lst_mean_c",
        "lst_uncertainty_mean_c",
        "delta_t_c",
        "cwsi_raw",
        "cwsi_relative",
        "thermal_stress_percentile",
        "thermal_quality_weight",
        "vpd_kpa",
    ],

    "sar": [
        "sar_vv_recent",
        "sar_vh_recent",
        "sar_vv_vh_ratio_recent",
        "sar_vv_robust_z",
        "sar_vv_change_7d_actual",
        "sar_vv_change_28d_actual",
        "sar_vh_change_7d_actual",
        "sar_vh_change_28d_actual",
        "days_since_sar",
    ],

    "weather": [
        "precip_sum_3d",
        "precip_days_3d",
        "et0_sum_3d",
        "vpd_mean_3d",
        "vpd_max_3d",
        "vpd_high_days_3d",
        "heat_days_3d",
        "precip_minus_et0_3d",
        "et0_minus_precip_3d",

        "precip_sum_7d",
        "precip_days_7d",
        "et0_sum_7d",
        "vpd_mean_7d",
        "vpd_max_7d",
        "vpd_high_days_7d",
        "heat_days_7d",
        "precip_minus_et0_7d",
        "et0_minus_precip_7d",

        "precip_sum_14d",
        "precip_days_14d",
        "et0_sum_14d",
        "vpd_mean_14d",
        "vpd_max_14d",
        "vpd_high_days_14d",
        "heat_days_14d",
        "precip_minus_et0_14d",
        "et0_minus_precip_14d",

        "precip_sum_30d",
        "precip_days_30d",
        "et0_sum_30d",
        "vpd_mean_30d",
        "vpd_max_30d",
        "vpd_high_days_30d",
        "heat_days_30d",
        "precip_minus_et0_30d",
        "et0_minus_precip_30d",

        "days_since_last_rain_daily",
        "consecutive_dry_days_daily",
    ],

    "crop_state": [
        "state_growth_stage_code",
        "state_gdd_accumulated",
        "state_days_since_cycle_onset",
    ],
}


ALL_FEATURES = []

feature_group_lookup = {}

for group, cols in FEATURE_GROUPS.items():

    for col in cols:

        if col in df.columns:

            ALL_FEATURES.append(
                col
            )

            feature_group_lookup[
                col
            ] = group


ALL_FEATURES = list(
    dict.fromkeys(
        ALL_FEATURES
    )
)


print(
    "\nFeatures audited:",
    len(ALL_FEATURES)
)


# ============================================================
# YEARLY FEATURE DISTRIBUTION
# ============================================================

rows = []

for feature in ALL_FEATURES:

    for year, g in df.groupby(
        "year"
    ):

        x = pd.to_numeric(
            g[feature],
            errors="coerce"
        )

        rows.append(
            {
                "feature_group":
                    feature_group_lookup[
                        feature
                    ],

                "feature":
                    feature,

                "year":
                    int(year),

                "n":
                    int(x.notna().sum()),

                "coverage":
                    float(x.notna().mean()),

                "mean":
                    x.mean(),

                "std":
                    x.std(),

                "min":
                    x.min(),

                "p05":
                    x.quantile(0.05),

                "median":
                    x.median(),

                "p95":
                    x.quantile(0.95),

                "max":
                    x.max(),
            }
        )


feature_drift = pd.DataFrame(
    rows
)


# ============================================================
# STANDARDIZED YEAR SHIFT
# ============================================================

# Compare each year against the training-era reference
# 2019-2021.

reference = (
    feature_drift[
        feature_drift["year"].isin(
            [2019, 2020, 2021]
        )
    ]
    .groupby("feature")
    .agg(
        reference_mean=(
            "mean",
            "mean"
        ),

        reference_std=(
            "std",
            "mean"
        ),
    )
    .reset_index()
)

latest = feature_drift.merge(
    reference,
    on="feature",
    how="left"
)

# Standardized difference of yearly mean.
latest["mean_shift_sd"] = (
    latest["mean"]
    - latest["reference_mean"]
) / latest[
    "reference_std"
].replace(
    0,
    np.nan
)


# ============================================================
# PRINT MOST SHIFTED FEATURES
# ============================================================

print(
    "\n=== LARGEST YEARLY SHIFTS ==="
)

for year in [
    2022,
    2023,
    2024,
    2025,
]:

    print(
        f"\nYEAR {year}"
    )

    x = (
        latest[
            latest["year"] == year
        ]
        .copy()
    )

    x["abs_shift"] = (
        x["mean_shift_sd"]
        .abs()
    )

    print(
        x.sort_values(
            "abs_shift",
            ascending=False
        )[
            [
                "feature_group",
                "feature",
                "mean",
                "reference_mean",
                "mean_shift_sd",
            ]
        ]
        .head(20)
        .to_string(
            index=False
        )
    )


# ============================================================
# TARGET DRIFT
# ============================================================

target_rows = []

for year, g in df.groupby(
    "year"
):

    y = g[
        "depletion_mm"
    ]

    target_rows.append(
        {
            "year":
                int(year),

            "n":
                len(y),

            "mean":
                y.mean(),

            "std":
                y.std(),

            "min":
                y.min(),

            "p25":
                y.quantile(0.25),

            "median":
                y.median(),

            "p75":
                y.quantile(0.75),

            "p95":
                y.quantile(0.95),

            "max":
                y.max(),
        }
    )


target_drift = pd.DataFrame(
    target_rows
)


print(
    "\n======================================"
)

print(
    "TARGET DISTRIBUTION BY YEAR"
)

print(
    "======================================"
)

print(
    target_drift.to_string(
        index=False
    )
)


# ============================================================
# TARGET / FEATURE CORRELATION BY YEAR
# ============================================================

corr_rows = []

for feature in ALL_FEATURES:

    for year, g in df.groupby(
        "year"
    ):

        x = pd.to_numeric(
            g[feature],
            errors="coerce"
        )

        y = g[
            "depletion_mm"
        ]

        pair = pd.DataFrame(
            {
                "x": x,
                "y": y,
            }
        ).dropna()

        if len(pair) < 10:

            corr = np.nan

        else:

            corr = pair[
                "x"
            ].corr(
                pair["y"]
            )

        corr_rows.append(
            {
                "feature_group":
                    feature_group_lookup[
                        feature
                    ],

                "feature":
                    feature,

                "year":
                    int(year),

                "n":
                    len(pair),

                "pearson_r":
                    corr,
            }
        )


corr_df = pd.DataFrame(
    corr_rows
)


# ============================================================
# CORRELATION STABILITY
# ============================================================

corr_summary = (
    corr_df
    .groupby(
        [
            "feature_group",
            "feature",
        ]
    )
    .agg(
        mean_r=(
            "pearson_r",
            "mean"
        ),

        std_r=(
            "pearson_r",
            "std"
        ),

        min_r=(
            "pearson_r",
            "min"
        ),

        max_r=(
            "pearson_r",
            "max"
        ),
    )
    .reset_index()
)

corr_summary[
    "abs_range"
] = (
    corr_summary["max_r"]
    - corr_summary["min_r"]
).abs()


print(
    "\n======================================"
)

print(
    "MOST UNSTABLE FEATURE/TARGET RELATIONSHIPS"
)

print(
    "======================================"
)

print(
    corr_summary
    .sort_values(
        "abs_range",
        ascending=False
    )
    .head(30)
    .to_string(
        index=False
    )
)


# ============================================================
# SAVE
# ============================================================

feature_drift.to_csv(
    OUT_FEATURE,
    index=False
)

target_drift.to_csv(
    OUT_TARGET,
    index=False
)


print(
    "\nFeature drift output:",
    OUT_FEATURE
)

print(
    "Target drift output:",
    OUT_TARGET
)