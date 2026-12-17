from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

BASE = Path(__file__).resolve().parent
PROC = BASE / "data" / "processed"

OBS = PROC / "disha_irrigation_observations.csv"
WEATHER = PROC / "disha_calendar_weather_features.csv"

OUT = PROC / "disha_feature_universe.csv"
QC = PROC / "disha_feature_universe_qc.csv"


# ============================================================
# LOAD
# ============================================================

print("Loading unified Disha observation table...")

obs = pd.read_csv(
    OBS,
    low_memory=False
)

print("Loading calendar weather features...")

weather = pd.read_csv(
    WEATHER,
    low_memory=False
)


# ============================================================
# NORMALIZE KEYS
# ============================================================

for frame in [obs, weather]:

    frame["plot_id"] = (
        frame["plot_id"]
        .astype(str)
        .str.strip()
    )

    frame["thermal_date"] = pd.to_datetime(
        frame["thermal_date"],
        errors="coerce"
    )


# ============================================================
# DUPLICATE CHECK
# ============================================================

obs_dupes = obs.duplicated(
    ["plot_id", "thermal_date"]
).sum()

weather_dupes = weather.duplicated(
    ["plot_id", "thermal_date"]
).sum()

print("\nDuplicate observation keys:", obs_dupes)
print("Duplicate weather keys:", weather_dupes)

if obs_dupes:
    raise RuntimeError(
        "Duplicate keys found in Disha observation table."
    )

if weather_dupes:
    raise RuntimeError(
        "Duplicate keys found in weather feature table."
    )


# ============================================================
# REMOVE REDUNDANT WEATHER DATE HELPER
# ============================================================

if "date" in weather.columns:

    weather = weather.drop(
        columns=["date"]
    )


# ============================================================
# MERGE
# ============================================================

print("\nMerging feature groups...")

df = obs.merge(
    weather,
    on=[
        "plot_id",
        "thermal_date"
    ],
    how="left",
    validate="one_to_one",
    suffixes=("", "_weather")
)


# ============================================================
# MERGE VALIDATION
# ============================================================

print("\n=== MERGE VALIDATION ===")

print(
    "Observation rows:",
    len(obs)
)

print(
    "Final rows:",
    len(df)
)

print(
    "Plots:",
    df["plot_id"].nunique()
)

if len(df) != len(obs):

    raise RuntimeError(
        "Feature-universe merge changed row count."
    )


# ============================================================
# FEATURE GROUP DEFINITIONS
# ============================================================

feature_groups = {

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
        "thermal_delta_t_v3_c",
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

    "crop_state": [
        "state_growth_stage_code",
        "state_gdd_accumulated",
        "state_days_since_cycle_onset",
        "gdd_cycle_progress",
    ],

    "weather_short": [
        "precip_sum_3d",
        "precip_days_3d",
        "et0_sum_3d",
        "vpd_mean_3d",
        "vpd_max_3d",
        "vpd_high_days_3d",
        "heat_days_3d",
        "precip_minus_et0_3d",
        "et0_minus_precip_3d",
    ],

    "weather_7d": [
        "precip_sum_7d",
        "precip_days_7d",
        "et0_sum_7d",
        "vpd_mean_7d",
        "vpd_max_7d",
        "vpd_high_days_7d",
        "heat_days_7d",
        "precip_minus_et0_7d",
        "et0_minus_precip_7d",
    ],

    "weather_14d": [
        "precip_sum_14d",
        "precip_days_14d",
        "et0_sum_14d",
        "vpd_mean_14d",
        "vpd_max_14d",
        "vpd_high_days_14d",
        "heat_days_14d",
        "precip_minus_et0_14d",
        "et0_minus_precip_14d",
    ],

    "weather_30d": [
        "precip_sum_30d",
        "precip_days_30d",
        "et0_sum_30d",
        "vpd_mean_30d",
        "vpd_max_30d",
        "vpd_high_days_30d",
        "heat_days_30d",
        "precip_minus_et0_30d",
        "et0_minus_precip_30d",
    ],

    "weather_persistence": [
        "days_since_last_rain_daily",
        "consecutive_dry_days_daily",
    ],
}


# ============================================================
# BUILD FEATURE LIST
# ============================================================

all_candidates = []

for group, columns in feature_groups.items():

    for column in columns:

        if column in df.columns:

            all_candidates.append(
                column
            )


# Remove duplicates while preserving order.
all_candidates = list(
    dict.fromkeys(all_candidates)
)


print(
    "\nCandidate feature count:",
    len(all_candidates)
)

print("\nCandidate feature groups:")

for group, columns in feature_groups.items():

    available = [
        c for c in columns
        if c in df.columns
    ]

    print(
        f"{group:25s}: {len(available)}"
    )


# ============================================================
# QUALITY / AVAILABILITY TABLE
# ============================================================

qc_rows = []

for feature in all_candidates:

    x = pd.to_numeric(
        df[feature],
        errors="coerce"
    )

    nonnull = int(
        x.notna().sum()
    )

    missing = int(
        x.isna().sum()
    )

    qc_rows.append(
        {
            "feature": feature,
            "n_rows": len(df),
            "non_null": nonnull,
            "missing": missing,
            "coverage_fraction":
                nonnull / len(df),
            "mean":
                x.mean(),
            "std":
                x.std(),
            "min":
                x.min(),
            "median":
                x.median(),
            "max":
                x.max(),
            "n_unique":
                x.nunique(dropna=True),
        }
    )


qc = pd.DataFrame(
    qc_rows
)


# ============================================================
# ADD GROUP LABEL
# ============================================================

feature_to_group = {}

for group, columns in feature_groups.items():

    for column in columns:

        feature_to_group[column] = group


qc["feature_group"] = (
    qc["feature"]
    .map(feature_to_group)
)


qc = qc[
    [
        "feature_group",
        "feature",
        "n_rows",
        "non_null",
        "missing",
        "coverage_fraction",
        "mean",
        "std",
        "min",
        "median",
        "max",
        "n_unique",
    ]
]


# ============================================================
# NUMERIC CLEANUP
# ============================================================

for feature in all_candidates:

    df[feature] = pd.to_numeric(
        df[feature],
        errors="coerce"
    )


# ============================================================
# IMPORTANT QUALITY FLAGS
# ============================================================

df["optical_available"] = (
    df["s2_ndvi"].notna()
).astype(int)

df["thermal_available"] = (
    df["cwsi_relative"].notna()
).astype(int)

df["sar_available"] = (
    df["sar_vv_recent"].notna()
).astype(int)

df["weather_7d_available"] = (
    df["precip_sum_7d"].notna()
).astype(int)


# ============================================================
# SOURCE / TEMPORAL QUALITY
# ============================================================

# These are not model predictors yet.
# They help us later determine whether an observation should
# receive reduced trust or special handling.

df["remote_sensing_quality_flag"] = (
    (
        df["optical_available"] == 1
    )
    & (
        df["thermal_available"] == 1
    )
    & (
        df["sar_available"] == 1
    )
).astype(int)


# ============================================================
# SAVE FULL FEATURE UNIVERSE
# ============================================================

df = df.sort_values(
    [
        "plot_id",
        "thermal_date"
    ]
).reset_index(drop=True)


df.to_csv(
    OUT,
    index=False
)

qc.to_csv(
    QC,
    index=False
)


# ============================================================
# REPORT
# ============================================================

print(
    "\n=== DISHA FEATURE UNIVERSE ==="
)

print(
    "Rows:",
    len(df)
)

print(
    "Plots:",
    df["plot_id"].nunique()
)

print(
    "Columns:",
    len(df.columns)
)

print(
    "Candidate predictors:",
    len(all_candidates)
)

print(
    "\nQuality flags:"
)

print(
    "Optical available:",
    df["optical_available"].sum()
)

print(
    "Thermal available:",
    df["thermal_available"].sum()
)

print(
    "SAR available:",
    df["sar_available"].sum()
)

print(
    "7-day weather available:",
    df["weather_7d_available"].sum()
)

print(
    "\nFeatures with <95% coverage:"
)

print(
    qc[
        qc["coverage_fraction"] < 0.95
    ][
        [
            "feature_group",
            "feature",
            "coverage_fraction",
        ]
    ].to_string(index=False)
)

print(
    "\nOutput:"
)

print(OUT)

print(
    "\nQC:"
)

print(QC)