from pathlib import Path

import pandas as pd


# ============================================================
# PATHS
# ============================================================

BASE = Path(__file__).resolve().parent
PROC = BASE / "data" / "processed"

THERMAL_SAR = PROC / "disha_s1_thermal_aligned_final.csv"
OPTICAL = PROC / "disha_s2_thermal_aligned.csv"

OUT = PROC / "disha_irrigation_observations.csv"


# ============================================================
# LOAD
# ============================================================

print("Loading thermal + SAR layer...")
thermal = pd.read_csv(
    THERMAL_SAR,
    low_memory=False
)

print("Loading date-safe Sentinel-2 layer...")
optical = pd.read_csv(
    OPTICAL,
    low_memory=False
)


# ============================================================
# NORMALIZE KEYS
# ============================================================

for df in [thermal, optical]:

    df["plot_id"] = (
        df["plot_id"]
        .astype(str)
        .str.strip()
    )

    df["thermal_date"] = pd.to_datetime(
        df["thermal_date"],
        errors="coerce"
    )


# ============================================================
# CHECK DUPLICATES
# ============================================================

thermal_dupes = thermal.duplicated(
    ["plot_id", "thermal_date"]
).sum()

optical_dupes = optical.duplicated(
    ["plot_id", "thermal_date"]
).sum()

print("\nDuplicate thermal keys:", thermal_dupes)
print("Duplicate optical keys:", optical_dupes)

if thermal_dupes > 0:
    raise RuntimeError(
        "Thermal/SAR layer contains duplicate plot/date keys."
    )

if optical_dupes > 0:
    raise RuntimeError(
        "Optical layer contains duplicate plot/date keys."
    )


# ============================================================
# SELECT THERMAL / SAR FEATURES
# ============================================================

thermal_columns = [
    "plot_id",
    "thermal_date",

    # Thermal state
    "lst_mean_c",
    "lst_uncertainty_mean_c",
    "delta_t_c",
    "cwsi_raw",
    "cwsi_relative",
    "thermal_stress_percentile",
    "thermal_delta_t_v3_c",
    "thermal_quality_weight",

    # Atmospheric demand available with thermal record
    "vpd_kpa",
    "ifs_vpd_kpa",
    "ifs_et0_mm",
    "ifs_precip_mm",
    "ifs_rootzone_sm_index",

    # Existing water context
    "water_deficit_mm",
    "rainfall_mm",

    # Crop state
    "state_growth_stage",
    "state_growth_stage_code",
    "state_gdd_accumulated",
    "state_days_since_cycle_onset",
    "gdd_cycle_progress",

    # Recent SAR
    "sar_date_recent",
    "sar_vv_recent",
    "sar_vh_recent",
    "sar_vv_vh_ratio_recent",
    "sar_vv_robust_z",

    # SAR temporal change
    "sar_vv_change_7d_actual",
    "sar_vv_change_28d_actual",
    "sar_vh_change_7d_actual",
    "sar_vh_change_28d_actual",

    # SAR freshness
    "days_since_sar",
    "sar_freshness",

    # Observation quality
    "thermal_pixel_fraction",
    "cwsi_quality_v3",
]


thermal_columns = [
    c for c in thermal_columns
    if c in thermal.columns
]

thermal_small = thermal[
    thermal_columns
].copy()


# ============================================================
# SELECT OPTICAL FEATURES
# ============================================================

optical_columns = [
    "plot_id",
    "thermal_date",

    "s2_date_selected",
    "s2_scene_id",
    "s2_days_before_thermal",

    "s2_selection_score",
    "s2_valid_fraction",
    "s2_cloud_probability_mean",

    "s2_ndvi",
    "s2_ndwi",

    "s2_ndre_b5",
    "s2_ndre_b6",
    "s2_ndre_b7",

    "s2_evi",
    "s2_lai",

    "s2_ndvi_count",
    "s2_lai_count",

    "s2_freshness",
]


optical_columns = [
    c for c in optical_columns
    if c in optical.columns
]

optical_small = optical[
    optical_columns
].copy()


# ============================================================
# MERGE
# ============================================================

print("\nMerging thermal/SAR + date-safe optical...")

df = thermal_small.merge(
    optical_small,
    on=[
        "plot_id",
        "thermal_date",
    ],
    how="left",
    validate="one_to_one"
)


# ============================================================
# MERGE COVERAGE CHECK
# ============================================================

print("\n=== MERGE CHECK ===")

print(
    "Thermal/SAR rows:",
    len(thermal_small)
)

print(
    "Unified rows:",
    len(df)
)

print(
    "Plots:",
    df["plot_id"].nunique()
)

print(
    "Rows with optical observation:",
    df["s2_scene_id"].notna().sum()
)

print(
    "Rows without optical observation:",
    df["s2_scene_id"].isna().sum()
)


if len(df) != len(thermal_small):

    raise RuntimeError(
        "Merge changed the number of thermal observations."
    )


# ============================================================
# NUMERIC CONVERSION
# ============================================================

for column in df.columns:

    if column in [
        "plot_id",
        "thermal_date",
        "sar_date_recent",
        "sar_date_lag7",
        "sar_date_lag28",
        "sar_freshness",
        "s2_date_selected",
        "s2_scene_id",
        "s2_freshness",
        "state_growth_stage",
    ]:
        continue

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )


# ============================================================
# DATE DIFFERENCES
# ============================================================

df["s2_days_before_thermal"] = pd.to_numeric(
    df["s2_days_before_thermal"],
    errors="coerce"
)

df["days_since_sar"] = pd.to_numeric(
    df["days_since_sar"],
    errors="coerce"
)


# ============================================================
# OPTICAL QUALITY FLAG
# ============================================================

def optical_quality(row):

    if pd.isna(row["s2_scene_id"]):
        return "NO_S2"

    days = row["s2_days_before_thermal"]
    valid = row["s2_valid_fraction"]
    cloud = row["s2_cloud_probability_mean"]

    if (
        pd.notna(days)
        and pd.notna(valid)
        and pd.notna(cloud)
        and days <= 3
        and valid >= 0.8
        and cloud <= 20
    ):
        return "HIGH"

    if (
        pd.notna(days)
        and pd.notna(valid)
        and days <= 7
        and valid >= 0.5
        and cloud <= 40
    ):
        return "MEDIUM"

    return "LOW"


df["s2_quality_class"] = df.apply(
    optical_quality,
    axis=1
)


# ============================================================
# SAR QUALITY FLAG
# ============================================================

def sar_quality(days):

    if pd.isna(days):
        return "NO_SAR"

    if days <= 3:
        return "HIGH"

    if days <= 7:
        return "MEDIUM"

    if days <= 14:
        return "LOW"

    return "STALE"


df["sar_quality_class"] = (
    df["days_since_sar"]
    .apply(sar_quality)
)


# ============================================================
# FINAL SORT
# ============================================================

df = df.sort_values(
    [
        "plot_id",
        "thermal_date",
    ]
).reset_index(drop=True)


# ============================================================
# SAVE
# ============================================================

df.to_csv(
    OUT,
    index=False
)


# ============================================================
# REPORT
# ============================================================

print("\n=== FINAL DISHA OBSERVATION TABLE ===")

print(
    "Rows:",
    len(df)
)

print(
    "Plots:",
    df["plot_id"].nunique()
)

print(
    "\nOptical quality:"
)

print(
    df["s2_quality_class"]
    .value_counts(dropna=False)
    .to_string()
)

print(
    "\nSAR quality:"
)

print(
    df["sar_quality_class"]
    .value_counts(dropna=False)
    .to_string()
)

print(
    "\nSelected optical age:"
)

print(
    df["s2_days_before_thermal"]
    .describe()
    .to_string()
)

print(
    "\nSAR age:"
)

print(
    df["days_since_sar"]
    .describe()
    .to_string()
)

print(
    "\nOutput:"
)

print(OUT)