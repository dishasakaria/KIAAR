from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

BASE = Path(__file__).resolve().parent
PROC = BASE / "data" / "processed"

INPUT = PROC / "disha_irrigation_observations.csv"

OUT = PROC / "disha_irrigation_temporal_features.csv"


# ============================================================
# LOAD
# ============================================================

print("Loading unified Disha observation table...")

df = pd.read_csv(
    INPUT,
    low_memory=False
)

df["thermal_date"] = pd.to_datetime(
    df["thermal_date"],
    errors="coerce"
)

df = df.sort_values(
    ["plot_id", "thermal_date"]
).reset_index(drop=True)


# ============================================================
# HELPER
# ============================================================

def numeric(col):

    if col not in df.columns:
        return None

    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

    return col


# ============================================================
# NUMERIC CORE VARIABLES
# ============================================================

core_numeric = [
    "s2_ndvi",
    "s2_ndwi",
    "s2_lai",
    "s2_ndre_b5",
    "s2_ndre_b6",
    "s2_ndre_b7",

    "cwsi_relative",
    "thermal_stress_percentile",

    "sar_vv_recent",
    "sar_vh_recent",
    "sar_vv_robust_z",

    "ifs_vpd_kpa",
    "ifs_et0_mm",
    "ifs_precip_mm",

    "thermal_quality_weight",
]

for col in core_numeric:
    numeric(col)


# ============================================================
# PER-PLOT TEMPORAL FEATURES
# ============================================================

parts = []


for plot_id, g in df.groupby(
    "plot_id",
    sort=False
):

    g = g.sort_values(
        "thermal_date"
    ).copy()

    # --------------------------------------------------------
    # Observation timing
    # --------------------------------------------------------

    g["days_since_previous_thermal"] = (
        g["thermal_date"].diff()
        .dt.total_seconds()
        / 86400.0
    )

    # --------------------------------------------------------
    # Helper for previous observation change
    # --------------------------------------------------------

    def previous_change(col):

        if col not in g.columns:
            return pd.Series(
                np.nan,
                index=g.index
            )

        return (
            g[col]
            - g[col].shift(1)
        )

    # --------------------------------------------------------
    # Spectral changes
    # --------------------------------------------------------

    g["ndvi_change_previous"] = (
        previous_change("s2_ndvi")
    )

    g["ndwi_change_previous"] = (
        previous_change("s2_ndwi")
    )

    g["lai_change_previous"] = (
        previous_change("s2_lai")
    )

    g["ndre_b6_change_previous"] = (
        previous_change("s2_ndre_b6")
    )

    # --------------------------------------------------------
    # Thermal changes
    # --------------------------------------------------------

    g["cwsi_change_previous"] = (
        previous_change("cwsi_relative")
    )

    g["thermal_stress_change_previous"] = (
        previous_change("thermal_stress_percentile")
    )

    # --------------------------------------------------------
    # SAR changes between thermal-aligned observations
    # --------------------------------------------------------

    g["sar_vv_change_between_thermal"] = (
        previous_change("sar_vv_recent")
    )

    g["sar_vh_change_between_thermal"] = (
        previous_change("sar_vh_recent")
    )

    # --------------------------------------------------------
    # Rolling thermal stress persistence
    #
    # Shift(1) ensures that the rolling window contains
    # information strictly BEFORE the current observation.
    # --------------------------------------------------------

    prior_cwsi = (
        g["cwsi_relative"]
        .shift(1)
    )

    prior_stress = (
        g["thermal_stress_percentile"]
        .shift(1)
    )

    g["cwsi_mean_previous_3"] = (
        prior_cwsi
        .rolling(
            window=3,
            min_periods=1
        )
        .mean()
    )

    g["cwsi_max_previous_3"] = (
        prior_cwsi
        .rolling(
            window=3,
            min_periods=1
        )
        .max()
    )

    g["stress_percentile_mean_previous_3"] = (
        prior_stress
        .rolling(
            window=3,
            min_periods=1
        )
        .mean()
    )

    # --------------------------------------------------------
    # NDVI / NDWI trajectory
    # --------------------------------------------------------

    prior_ndvi = (
        g["s2_ndvi"]
        .shift(1)
    )

    prior_ndwi = (
        g["s2_ndwi"]
        .shift(1)
    )

    g["ndvi_mean_previous_3"] = (
        prior_ndvi
        .rolling(
            3,
            min_periods=1
        )
        .mean()
    )

    g["ndwi_mean_previous_3"] = (
        prior_ndwi
        .rolling(
            3,
            min_periods=1
        )
        .mean()
    )

    # --------------------------------------------------------
    # SAR persistence
    # --------------------------------------------------------

    prior_sar = (
        g["sar_vv_recent"]
        .shift(1)
    )

    g["sar_vv_mean_previous_3"] = (
        prior_sar
        .rolling(
            3,
            min_periods=1
        )
        .mean()
    )

    g["sar_vv_min_previous_3"] = (
        prior_sar
        .rolling(
            3,
            min_periods=1
        )
        .min()
    )

    g["sar_vv_max_previous_3"] = (
        prior_sar
        .rolling(
            3,
            min_periods=1
        )
        .max()
    )

    # --------------------------------------------------------
    # VPD / atmospheric demand
    # --------------------------------------------------------

    prior_vpd = (
        g["ifs_vpd_kpa"]
        .shift(1)
    )

    prior_et0 = (
        g["ifs_et0_mm"]
        .shift(1)
    )

    prior_precip = (
        g["ifs_precip_mm"]
        .shift(1)
    )

    g["vpd_mean_previous_3"] = (
        prior_vpd
        .rolling(
            3,
            min_periods=1
        )
        .mean()
    )

    g["vpd_max_previous_3"] = (
        prior_vpd
        .rolling(
            3,
            min_periods=1
        )
        .max()
    )

    g["et0_sum_previous_3"] = (
        prior_et0
        .rolling(
            3,
            min_periods=1
        )
        .sum()
    )

    g["precip_sum_previous_3"] = (
        prior_precip
        .rolling(
            3,
            min_periods=1
        )
        .sum()
    )

    # --------------------------------------------------------
    # Atmospheric water-balance proxy
    # --------------------------------------------------------

    g["precip_minus_et0_previous_3"] = (
        g["precip_sum_previous_3"]
        - g["et0_sum_previous_3"]
    )

    # --------------------------------------------------------
    # Stress flags
    #
    # Thresholds are deliberately descriptive candidates.
    # We will optimize / validate them later.
    # --------------------------------------------------------

    g["thermal_stress_flag"] = (
        g["thermal_stress_percentile"]
        >= 75
    ).astype(float)

    prior_stress_flag = (
        g["thermal_stress_flag"]
        .shift(1)
    )

    g["high_thermal_stress_count_previous_3"] = (
        prior_stress_flag
        .rolling(
            3,
            min_periods=1
        )
        .sum()
    )

    # --------------------------------------------------------
    # Consecutive prior high-stress observations
    # --------------------------------------------------------

    flags = (
        prior_stress_flag
        .fillna(0)
        .astype(int)
        .tolist()
    )

    consecutive = []
    count = 0

    for flag in flags:

        if flag == 1:
            count += 1
        else:
            count = 0

        consecutive.append(count)

    g["consecutive_prior_high_thermal_stress"] = (
        consecutive
    )

    parts.append(g)


# ============================================================
# COMBINE
# ============================================================

result = pd.concat(
    parts,
    ignore_index=True
)


# ============================================================
# VALIDATION
# ============================================================

print(
    "\n=== TEMPORAL FEATURE VALIDATION ==="
)

print(
    "Rows:",
    len(result)
)

print(
    "Plots:",
    result["plot_id"].nunique()
)

new_features = [
    "ndvi_change_previous",
    "ndwi_change_previous",
    "lai_change_previous",
    "cwsi_change_previous",
    "sar_vv_change_between_thermal",

    "cwsi_mean_previous_3",
    "cwsi_max_previous_3",
    "stress_percentile_mean_previous_3",

    "ndvi_mean_previous_3",
    "ndwi_mean_previous_3",

    "sar_vv_mean_previous_3",

    "vpd_mean_previous_3",
    "vpd_max_previous_3",
    "et0_sum_previous_3",
    "precip_sum_previous_3",
    "precip_minus_et0_previous_3",

    "high_thermal_stress_count_previous_3",
    "consecutive_prior_high_thermal_stress",
]

print(
    "\nNew feature availability:"
)

for col in new_features:

    if col in result.columns:

        print(
            f"{col:45s}",
            int(
                result[col].notna().sum()
            ),
            "/",
            len(result)
        )


# ============================================================
# SAVE
# ============================================================

result.to_csv(
    OUT,
    index=False
)

print(
    "\nOutput:"
)

print(
    OUT
)