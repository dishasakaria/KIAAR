from pathlib import Path
import json
import pandas as pd

BASE = Path(__file__).resolve().parent
PROC = BASE / "data" / "processed"

FEATURE_UNIVERSE = PROC / "disha_feature_universe_causal.csv"

MANIFEST_CSV = PROC / "disha_irrigation_baseline_features.csv"
MANIFEST_JSON = PROC / "disha_irrigation_experiment_manifest.json"


# ============================================================
# APPROVED IRRIGATION BASELINE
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

    

    "weather_3d": [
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


BASELINE_FEATURES = list(
    dict.fromkeys(
        f
        for group in FEATURE_GROUPS.values()
        for f in group
    )
)


# CWSI was deliberately removed from the production baseline
# after the causal sensitivity test.
EXCLUDED_RESEARCH_FEATURES = [
    "cwsi_relative",
]


# ============================================================
# LOAD UNIVERSE
# ============================================================

print("Loading causal feature universe...")

df = pd.read_csv(
    FEATURE_UNIVERSE,
    low_memory=False,
)

print("Rows:", len(df))
print("Plots:", df["plot_id"].nunique())


# ============================================================
# VALIDATE FEATURE NAMES
# ============================================================

missing = [
    f
    for f in BASELINE_FEATURES
    if f not in df.columns
]

if missing:
    raise RuntimeError(
        "Baseline features missing from feature universe:\n"
        + "\n".join(missing)
    )


print(
    "\nBaseline feature count:",
    len(BASELINE_FEATURES)
)

print(
    "Excluded research features:",
    EXCLUDED_RESEARCH_FEATURES
)


# ============================================================
# COVERAGE
# ============================================================

rows = []

for group_name, features in FEATURE_GROUPS.items():

    for feature in features:

        coverage = (
            df[feature]
            .notna()
            .mean()
        )

        rows.append(
            {
                "feature_group":
                    group_name,

                "feature":
                    feature,

                "coverage_fraction":
                    coverage,

                "coverage_percent":
                    coverage * 100,

                "status":
                    (
                        "APPROVED_BASELINE"
                    ),
            }
        )


# Explicitly record the excluded CWSI feature.

if "cwsi_relative" in df.columns:

    rows.append(
        {
            "feature_group":
                "thermal",

            "feature":
                "cwsi_relative",

            "coverage_fraction":
                df[
                    "cwsi_relative"
                ].notna().mean(),

            "coverage_percent":
                (
                    df[
                        "cwsi_relative"
                    ]
                    .notna()
                    .mean()
                    * 100
                ),

            "status":
                "EXCLUDED_RESEARCH",
        }
    )


manifest = pd.DataFrame(
    rows
)


# ============================================================
# SUMMARY COUNTS
# ============================================================

group_counts = {
    group:
        len(features)
    for group, features
    in FEATURE_GROUPS.items()
}


# ============================================================
# SAVE CSV
# ============================================================

manifest.to_csv(
    MANIFEST_CSV,
    index=False
)


# ============================================================
# SAVE JSON
# ============================================================

experiment_manifest = {

    "project":
        "Disha irrigation advisory system",

    "purpose":
        "Frozen causal baseline before external-data experiments",

    "feature_universe":
        str(
            FEATURE_UNIVERSE
        ),

    "baseline_feature_count":
        len(BASELINE_FEATURES),

    "baseline_features":
        BASELINE_FEATURES,

    "feature_groups":
        FEATURE_GROUPS,

    "group_counts":
        group_counts,

    "excluded_research_features":
        EXCLUDED_RESEARCH_FEATURES,

    "current_best_future_year_metrics":
        {
            "pooled_RMSE_mm":
                22.127315,

            "pooled_MAE_mm":
                17.615677,

            "pooled_R2":
                0.144155,

            "pooled_F1":
                0.416000,

            "pooled_ROC_AUC":
                0.753714,

            "pooled_PR_AUC":
                0.523372,
        },

    "CHIRPS_status":
        "TESTED_NEGLIGIBLE_INCREMENTAL_GAIN",

    "CWSI_status":
        "EXCLUDED_FROM_CORE_BASELINE",

}


with open(
    MANIFEST_JSON,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        experiment_manifest,
        f,
        indent=2
    )


# ============================================================
# PRINT
# ============================================================

print(
    "\n=========================================="
)

print(
    "IRRIGATION BASELINE MANIFEST"
)

print(
    "=========================================="
)

for group, count in group_counts.items():

    print(
        f"{group:22s}: {count}"
    )

print(
    "------------------------------------------"
)

print(
    f"{'TOTAL':22s}: "
    f"{len(BASELINE_FEATURES)}"
)


print(
    "\nMinimum coverage:"
)

print(
    manifest[
        manifest["status"]
        == "APPROVED_BASELINE"
    ][
        "coverage_fraction"
    ].min()
)


print(
    "\nOutput:",
    MANIFEST_CSV
)

print(
    "Experiment manifest:",
    MANIFEST_JSON
)