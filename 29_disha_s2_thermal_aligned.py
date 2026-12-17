from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

BASE = Path(__file__).resolve().parent
PROC = BASE / "data" / "processed"

THERMAL = PROC / "landsat_thermal_enhanced.csv"
S2_SCENES = PROC / "disha_s2_scene_level.csv"

OUT = PROC / "disha_s2_thermal_aligned.csv"


# ============================================================
# CONFIG
# ============================================================

MAX_LOOKBACK_DAYS = 30

# Minimum acceptable fraction of the plot's own historical
# maximum valid S2 pixels.
MIN_VALID_FRACTION = 0.20


# ============================================================
# LOAD
# ============================================================

print("Loading thermal observations...")

thermal = pd.read_csv(
    THERMAL,
    low_memory=False
)

print("Loading Sentinel-2 scene-level archive...")

s2 = pd.read_csv(
    S2_SCENES,
    low_memory=False
)


# ============================================================
# NORMALIZE IDS / DATES
# ============================================================

thermal["plot_id"] = (
    thermal["plot_id"]
    .astype(str)
    .str.strip()
)

s2["plot_id"] = (
    s2["plot_id"]
    .astype(str)
    .str.strip()
)

thermal["thermal_date"] = pd.to_datetime(
    thermal["acquisition_date"],
    errors="coerce"
)

s2["s2_date"] = pd.to_datetime(
    s2["acquisition_date"],
    errors="coerce"
)


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

required_thermal = [
    "plot_id",
    "thermal_date",
]

required_s2 = [
    "plot_id",
    "s2_date",
    "scene_id",
    "ndvi_mean",
    "ndwi_mean",
    "ndre_b5_mean",
    "ndre_b6_mean",
    "ndre_b7_mean",
    "evi_mean",
    "lai_mean",
    "cloud_probability_mean",
    "ndvi_count",
    "lai_count",
]

missing_thermal = [
    c for c in required_thermal
    if c not in thermal.columns
]

missing_s2 = [
    c for c in required_s2
    if c not in s2.columns
]

if missing_thermal:
    raise RuntimeError(
        f"Missing thermal columns: {missing_thermal}"
    )

if missing_s2:
    raise RuntimeError(
        f"Missing Sentinel-2 columns: {missing_s2}"
    )


# ============================================================
# NUMERIC CONVERSION
# ============================================================

numeric_s2 = [
    "ndvi_mean",
    "ndwi_mean",
    "ndre_b5_mean",
    "ndre_b6_mean",
    "ndre_b7_mean",
    "evi_mean",
    "lai_mean",
    "cloud_probability_mean",
    "ndvi_count",
    "ndwi_count",
    "ndre_b5_count",
    "ndre_b6_count",
    "ndre_b7_count",
    "evi_count",
    "lai_count",
]

for c in numeric_s2:

    if c in s2.columns:

        s2[c] = pd.to_numeric(
            s2[c],
            errors="coerce"
        )


# ============================================================
# REMOVE INVALID DATES
# ============================================================

thermal = thermal.dropna(
    subset=[
        "plot_id",
        "thermal_date",
    ]
).copy()

s2 = s2.dropna(
    subset=[
        "plot_id",
        "s2_date",
    ]
).copy()


# ============================================================
# REMOVE DUPLICATE PLOT/SCENE RECORDS
# ============================================================

s2 = s2.drop_duplicates(
    subset=[
        "plot_id",
        "scene_id",
    ],
    keep="last"
)


# ============================================================
# PLOT-SPECIFIC VALID-PIXEL BASELINE
# ============================================================

# A plot's possible valid-pixel count varies with geometry.
# Therefore do not use one global pixel threshold.

plot_reference = (
    s2.groupby("plot_id")["ndvi_count"]
    .quantile(0.90)
    .rename("plot_reference_pixels")
    .reset_index()
)

s2 = s2.merge(
    plot_reference,
    on="plot_id",
    how="left"
)

s2["valid_fraction"] = (
    s2["ndvi_count"]
    / s2["plot_reference_pixels"]
)

s2["valid_fraction"] = (
    s2["valid_fraction"]
    .clip(upper=1)
)


# ============================================================
# KEEP ONLY SCENES WITH SOME VALID DATA
# ============================================================

s2 = s2[
    s2["ndvi_count"].notna()
    & (s2["ndvi_count"] > 0)
].copy()


# ============================================================
# SELECTION FUNCTION
# ============================================================

def select_best_s2(
    plot_id,
    thermal_date
):

    candidates = s2[
        s2["plot_id"] == plot_id
    ].copy()

    if candidates.empty:
        return None

    # --------------------------------------------------------
    # Only data available at or before thermal date
    # --------------------------------------------------------

    candidates = candidates[
        candidates["s2_date"] <= thermal_date
    ].copy()

    if candidates.empty:
        return None

    # --------------------------------------------------------
    # Calendar distance
    # --------------------------------------------------------

    candidates["days_before_thermal"] = (
        thermal_date
        - candidates["s2_date"]
    ).dt.total_seconds() / 86400.0

    # --------------------------------------------------------
    # Limit lookback window
    # --------------------------------------------------------

    candidates = candidates[
        candidates["days_before_thermal"]
        <= MAX_LOOKBACK_DAYS
    ].copy()

    if candidates.empty:
        return None

    # --------------------------------------------------------
    # Require at least moderate valid coverage when possible
    # --------------------------------------------------------

    quality_candidates = candidates[
        candidates["valid_fraction"]
        >= MIN_VALID_FRACTION
    ].copy()

    # Prefer quality-qualified scenes.
    # If none exist, fall back to any valid scene within
    # the 30-day window rather than manufacturing a value.
    if not quality_candidates.empty:

        candidates = quality_candidates

    # --------------------------------------------------------
    # Quality score
    #
    # Recency is dominant because irrigation advisory requires
    # a recent crop-state observation.
    #
    # Coverage and cloud probability provide secondary quality
    # information.
    # --------------------------------------------------------

    candidates["recency_score"] = np.exp(
        -candidates["days_before_thermal"] / 10.0
    )

    candidates["coverage_score"] = (
        candidates["valid_fraction"]
        .clip(0, 1)
    )

    cloud_quality = (
        1
        - (
            candidates["cloud_probability_mean"]
            .fillna(100)
            / 100
        )
    )

    candidates["cloud_quality_score"] = (
        cloud_quality.clip(0, 1)
    )

    candidates["selection_score"] = (
        0.70 * candidates["recency_score"]
        + 0.20 * candidates["coverage_score"]
        + 0.10 * candidates["cloud_quality_score"]
    )

    # Highest score wins.
    # In a tie, use the most recent scene.
    candidates = candidates.sort_values(
        [
            "selection_score",
            "s2_date",
            "valid_fraction",
        ],
        ascending=[
            False,
            False,
            False,
        ]
    )

    return candidates.iloc[0]


# ============================================================
# ALIGN EACH THERMAL OBSERVATION
# ============================================================

print(
    "\nAligning Sentinel-2 observations "
    "to thermal dates..."
)

rows = []

for idx, thermal_row in thermal.iterrows():

    if idx % 100 == 0:

        print(
            f"  Processed "
            f"{idx + 1}/{len(thermal)}"
        )

    plot_id = thermal_row["plot_id"]
    thermal_date = thermal_row["thermal_date"]

    selected = select_best_s2(
        plot_id,
        thermal_date
    )

    row = {
        "plot_id":
            plot_id,

        "thermal_date":
            thermal_date,

        "s2_date_selected":
            pd.NaT,

        "s2_scene_id":
            None,

        "s2_days_before_thermal":
            np.nan,

        "s2_selection_score":
            np.nan,

        "s2_valid_fraction":
            np.nan,

        "s2_cloud_probability_mean":
            np.nan,

        "s2_ndvi":
            np.nan,

        "s2_ndwi":
            np.nan,

        "s2_ndre_b5":
            np.nan,

        "s2_ndre_b6":
            np.nan,

        "s2_ndre_b7":
            np.nan,

        "s2_evi":
            np.nan,

        "s2_lai":
            np.nan,

        "s2_ndvi_count":
            np.nan,

        "s2_lai_count":
            np.nan,
    }

    if selected is not None:

        row.update(
            {
                "s2_date_selected":
                    selected["s2_date"],

                "s2_scene_id":
                    selected["scene_id"],

                "s2_days_before_thermal":
                    selected[
                        "days_before_thermal"
                    ],

                "s2_selection_score":
                    selected[
                        "selection_score"
                    ],

                "s2_valid_fraction":
                    selected[
                        "valid_fraction"
                    ],

                "s2_cloud_probability_mean":
                    selected[
                        "cloud_probability_mean"
                    ],

                "s2_ndvi":
                    selected["ndvi_mean"],

                "s2_ndwi":
                    selected["ndwi_mean"],

                "s2_ndre_b5":
                    selected[
                        "ndre_b5_mean"
                    ],

                "s2_ndre_b6":
                    selected[
                        "ndre_b6_mean"
                    ],

                "s2_ndre_b7":
                    selected[
                        "ndre_b7_mean"
                    ],

                "s2_evi":
                    selected["evi_mean"],

                "s2_lai":
                    selected["lai_mean"],

                "s2_ndvi_count":
                    selected["ndvi_count"],

                "s2_lai_count":
                    selected["lai_count"],
            }
        )

    rows.append(row)


aligned = pd.DataFrame(rows)


# ============================================================
# MERGE THERMAL FEATURES BACK
# ============================================================

thermal_features = thermal.copy()

thermal_features = thermal_features.rename(
    columns={
        "acquisition_date":
            "thermal_acquisition_date"
    }
)

# Keep all original thermal variables.
# Align using plot_id + thermal_date.
thermal_features["thermal_date"] = pd.to_datetime(
    thermal_features["thermal_acquisition_date"],
    errors="coerce"
)

thermal_features = thermal_features.drop(
    columns=["thermal_date"]
)


# ============================================================
# BASIC VALIDATION
# ============================================================

print(
    "\n=== VALIDATION ==="
)

print(
    "Thermal observations:",
    len(aligned)
)

print(
    "Plots:",
    aligned["plot_id"].nunique()
)

print(
    "Rows with S2:",
    aligned["s2_scene_id"].notna().sum()
)

print(
    "Rows without S2:",
    aligned["s2_scene_id"].isna().sum()
)

print(
    "\nS2 days before thermal:"
)

print(
    aligned[
        "s2_days_before_thermal"
    ].describe().to_string()
)

print(
    "\nS2 freshness buckets:"
)

def s2_freshness(days):

    if pd.isna(days):
        return "NO_S2"

    if days <= 3:
        return "0_3_DAYS"

    if days <= 7:
        return "4_7_DAYS"

    if days <= 14:
        return "8_14_DAYS"

    return "15_30_DAYS"


aligned["s2_freshness"] = (
    aligned[
        "s2_days_before_thermal"
    ].apply(s2_freshness)
)

print(
    aligned[
        "s2_freshness"
    ].value_counts()
    .to_string()
)


# ============================================================
# SAVE
# ============================================================

aligned = aligned.sort_values(
    [
        "plot_id",
        "thermal_date",
    ]
).reset_index(drop=True)

aligned.to_csv(
    OUT,
    index=False
)

print(
    "\nOutput:"
)

print(
    OUT
)