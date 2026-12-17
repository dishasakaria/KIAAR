from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

BASE = Path(__file__).resolve().parent
PROC = BASE / "data" / "processed"

UNIVERSE = PROC / "disha_feature_universe.csv"
THERMAL = PROC / "landsat_thermal_enhanced.csv"
SAR_WEEKLY = PROC / "disha_sentinel1_weekly_enhanced.csv"

OUT = PROC / "disha_feature_universe_causal.csv"
AUDIT = PROC / "disha_causal_normalization_audit.csv"


# ============================================================
# SETTINGS
# ============================================================

# These are deliberately conservative.
# They prevent unstable estimates at the beginning of the
# time series.

MIN_THERMAL_HISTORY = 96
MIN_VPD_BIN_OBSERVATIONS = 12
NUMBER_OF_VPD_BINS = 8

# Same broad stress-envelope quantiles used conceptually by
# the existing CWSI method.
LOWER_QUANTILE = 0.20
UPPER_QUANTILE = 0.85

# Robust-z denominator.
MAD_SCALE = 1.4826


# ============================================================
# HELPERS
# ============================================================

def mad(values):
    values = np.asarray(
        values,
        dtype=float
    )

    values = values[
        np.isfinite(values)
    ]

    if len(values) == 0:
        return np.nan

    med = np.median(values)

    return np.median(
        np.abs(values - med)
    )


def fit_causal_vpd_envelope(
    historical
):
    """
    Fit a VPD-dependent thermal envelope using ONLY
    observations strictly before the current target date.

    No future observations are permitted.

    We deliberately do not use archive-wide water_deficit
    quantiles here because water_deficit_mm is too closely
    related to the modeled water-state target.
    """

    usable = historical.copy()

    required = [
        "delta_t_c",
        "vpd_kpa",
    ]

    for col in required:

        usable[col] = pd.to_numeric(
            usable[col],
            errors="coerce"
        )

    usable = usable[
        usable["delta_t_c"].notna()
        &
        usable["vpd_kpa"].notna()
        &
        np.isfinite(
            usable["delta_t_c"]
        )
        &
        np.isfinite(
            usable["vpd_kpa"]
        )
    ].copy()

    if len(usable) < MIN_THERMAL_HISTORY:

        return None

    vpd_values = usable[
        "vpd_kpa"
    ]

    vpd_min = 0.0

    # Fixed upper bound prevents the envelope domain from
    # changing because of future observations.
    vpd_max = 6.0

    usable = usable[
        usable["vpd_kpa"].between(
            vpd_min,
            vpd_max
        )
    ].copy()

    if len(usable) < MIN_THERMAL_HISTORY:

        return None

    edges = np.linspace(
        vpd_min,
        vpd_max,
        NUMBER_OF_VPD_BINS + 1
    )

    rows = []

    for low, high in zip(
        edges[:-1],
        edges[1:]
    ):

        subset = usable[
            (
                usable["vpd_kpa"]
                >= low
            )
            &
            (
                usable["vpd_kpa"]
                < high
            )
        ]

        if len(subset) < MIN_VPD_BIN_OBSERVATIONS:

            continue

        rows.append(
            {
                "vpd_mid":
                    float(
                        subset[
                            "vpd_kpa"
                        ].median()
                    ),

                "delta_low":
                    float(
                        subset[
                            "delta_t_c"
                        ].quantile(
                            LOWER_QUANTILE
                        )
                    ),

                "delta_high":
                    float(
                        subset[
                            "delta_t_c"
                        ].quantile(
                            UPPER_QUANTILE
                        )
                    ),

                "n":
                    len(subset),
            }
        )

    envelope = pd.DataFrame(
        rows
    )

    if len(envelope) < 3:

        return None

    weights = np.sqrt(
        envelope["n"].to_numpy(
            dtype=float
        )
    )

    x = envelope[
        "vpd_mid"
    ].to_numpy(
        dtype=float
    )

    low_y = envelope[
        "delta_low"
    ].to_numpy(
        dtype=float
    )

    high_y = envelope[
        "delta_high"
    ].to_numpy(
        dtype=float
    )

    low_coef = np.polyfit(
        x,
        low_y,
        1,
        w=weights
    )

    high_coef = np.polyfit(
        x,
        high_y,
        1,
        w=weights
    )

    return (
        low_coef,
        high_coef,
        len(usable),
        len(envelope),
    )


# ============================================================
# LOAD FEATURE UNIVERSE
# ============================================================

print(
    "Loading feature universe..."
)

universe = pd.read_csv(
    UNIVERSE,
    low_memory=False
)

universe["plot_id"] = (
    universe["plot_id"]
    .astype(str)
    .str.strip()
)

universe["thermal_date"] = pd.to_datetime(
    universe["thermal_date"],
    errors="coerce"
)

print(
    "Feature rows:",
    len(universe)
)

print(
    "Feature plots:",
    universe["plot_id"].nunique()
)


# ============================================================
# LOAD THERMAL SOURCE
# ============================================================

print(
    "\nLoading Landsat thermal source..."
)

thermal = pd.read_csv(
    THERMAL,
    low_memory=False
)

thermal["plot_id"] = (
    thermal["plot_id"]
    .astype(str)
    .str.strip()
)

thermal["acquisition_date"] = pd.to_datetime(
    thermal["acquisition_date"],
    errors="coerce"
)

thermal["thermal_date"] = (
    thermal["acquisition_date"]
    .dt.normalize()
)


# ============================================================
# CHECK REQUIRED THERMAL COLUMNS
# ============================================================

required_thermal = [
    "plot_id",
    "thermal_date",
    "delta_t_c",
    "vpd_kpa",
    "lst_median_c",
    "lst_uncertainty_median_c",
    "thermal_pixel_count",
    "thermal_quality_weight",
    "canopy_ndvi",
]

missing = [
    c
    for c in required_thermal
    if c not in thermal.columns
]

if missing:

    raise RuntimeError(
        "Missing thermal columns: "
        + str(missing)
    )


# ============================================================
# DEDUPLICATE THERMAL SOURCE
# ============================================================

thermal = (
    thermal
    .sort_values(
        [
            "thermal_date",
            "plot_id",
        ]
    )
    .drop_duplicates(
        [
            "plot_id",
            "thermal_date",
        ],
        keep="first"
    )
    .reset_index(drop=True)
)


# ============================================================
# SORT
# ============================================================

thermal = thermal.sort_values(
    [
        "thermal_date",
        "plot_id",
    ]
).reset_index(drop=True)


# ============================================================
# CREATE QUALITY MASK
# ============================================================

thermal["causal_reference_quality"] = (

    thermal["lst_median_c"].notna()
    &
    thermal["tair_selected_c"].notna()
    &
    thermal["vpd_kpa"].notna()
    &
    thermal["delta_t_c"].notna()
    &
    thermal["lst_uncertainty_median_c"].notna()
    &
    (
        thermal["lst_uncertainty_median_c"]
        <= 2.0
    )
    &
    (
        thermal["thermal_pixel_count"]
        .fillna(0)
        >= 5
    )
    &
    thermal["canopy_ndvi"].notna()
    &
    (
        thermal["canopy_ndvi"]
        >= 0.45
    )
)
if "state_cycle_qc_status" in thermal.columns:

    thermal["causal_reference_quality"] &= (
        thermal["state_cycle_qc_status"]
        .isin(
            [
                "validated",
                "probable",
                "uncertain",
            ]
        )
    )


# ============================================================
# CAUSAL THERMAL FEATURES
# ============================================================

thermal[
    "thermal_stress_percentile_causal"
] = np.nan

thermal[
    "cwsi_relative_causal"
] = np.nan

thermal[
    "thermal_causal_history_n"
] = 0

thermal[
    "cwsi_causal_history_n"
] = 0

thermal[
    "cwsi_causal_vpd_bins"
] = 0


# ============================================================
# PROCESS THERMAL OBSERVATIONS CHRONOLOGICALLY
# ============================================================

thermal_dates = sorted(
    thermal[
        "thermal_date"
    ].dropna().unique()
)

print(
    "\nBuilding causal thermal features..."
)

for counter, current_date in enumerate(
    thermal_dates,
    start=1
):

    current_mask = (
        thermal[
            "thermal_date"
        ] == current_date
    )

    # STRICTLY prior observations.
    # Same-day observations are excluded.
    historical = thermal[
        thermal[
            "thermal_date"
        ] < current_date
    ].copy()

    # --------------------------------------------------------
    # HISTORICAL QUALITY FILTER
    # --------------------------------------------------------

    historical = historical[
        historical[
            "causal_reference_quality"
        ]
    ].copy()

    history_n = len(
        historical
    )

    if history_n == 0:

        continue

    # --------------------------------------------------------
    # THERMAL STRESS PERCENTILE
    # --------------------------------------------------------

    delta_history = historical[
        "delta_t_c"
    ].dropna().to_numpy(
        dtype=float
    )

    if len(delta_history) >= 1:

        current_delta = pd.to_numeric(
            thermal.loc[
                current_mask,
                "delta_t_c"
            ],
            errors="coerce"
        ).to_numpy(
            dtype=float
        )

        valid_current = np.isfinite(
            current_delta
        )

        percentile_values = np.full(
            len(current_delta),
            np.nan
        )

        for i, value in enumerate(
            current_delta
        ):

            if not np.isfinite(value):
                continue

            percentile_values[i] = (
                100.0
                *
                np.mean(
                    delta_history
                    <= value
                )
            )

        target_index = thermal.index[
            current_mask
        ]

        thermal.loc[
            target_index,
            "thermal_stress_percentile_causal"
        ] = percentile_values


    thermal.loc[
        current_mask,
        "thermal_causal_history_n"
    ] = history_n


    # --------------------------------------------------------
    # CAUSAL CWSI
    # --------------------------------------------------------

    if history_n >= MIN_THERMAL_HISTORY:

        envelope = (
            fit_causal_vpd_envelope(
                historical
            )
        )

        if envelope is not None:

            (
                low_coef,
                high_coef,
                usable_n,
                vpd_bins,
            ) = envelope

            current_vpd = pd.to_numeric(
                thermal.loc[
                    current_mask,
                    "vpd_kpa"
                ],
                errors="coerce"
            ).to_numpy(
                dtype=float
            )

            current_delta = pd.to_numeric(
                thermal.loc[
                    current_mask,
                    "delta_t_c"
                ],
                errors="coerce"
            ).to_numpy(
                dtype=float
            )

            low_baseline = (
                low_coef[0]
                * current_vpd
                +
                low_coef[1]
            )

            high_baseline = (
                high_coef[0]
                * current_vpd
                +
                high_coef[1]
            )

            span = (
                high_baseline
                - low_baseline
            )

            # Same minimum envelope width used by the
            # existing CWSI implementation.
            high_baseline = np.where(
                span >= 1.0,
                high_baseline,
                low_baseline + 1.0
            )

            raw = (
                current_delta
                - low_baseline
            ) / (
                high_baseline
                - low_baseline
            )

            causal_cwsi = np.clip(
                raw,
                0.0,
                1.0
            )

            causal_cwsi[
                ~np.isfinite(
                    current_vpd
                )
            ] = np.nan

            causal_cwsi[
                ~np.isfinite(
                    current_delta
                )
            ] = np.nan

            target_index = thermal.index[
                current_mask
            ]

            thermal.loc[
                target_index,
                "cwsi_relative_causal"
            ] = causal_cwsi

            thermal.loc[
                target_index,
                "cwsi_causal_history_n"
            ] = usable_n

            thermal.loc[
                target_index,
                "cwsi_causal_vpd_bins"
            ] = vpd_bins


    if (
        counter == 1
        or counter % 50 == 0
        or counter == len(thermal_dates)
    ):

        print(
            f"  Processed {counter}/"
            f"{len(thermal_dates)} dates"
        )


# ============================================================
# LOAD RAW WEEKLY SAR
# ============================================================

print(
    "\nLoading Sentinel-1 weekly source..."
)

sar = pd.read_csv(
    SAR_WEEKLY,
    low_memory=False
)

sar["plot_id"] = (
    sar["plot_id"]
    .astype(str)
    .str.strip()
)

sar["week_start"] = pd.to_datetime(
    sar["week_start"],
    errors="coerce"
)

sar["vv_mean_db"] = pd.to_numeric(
    sar["vv_mean_db"],
    errors="coerce"
)

sar = sar[
    sar[
        "week_start"
    ].notna()
    &
    sar[
        "vv_mean_db"
    ].notna()
].copy()

sar = sar.sort_values(
    [
        "plot_id",
        "week_start",
    ]
).reset_index(drop=True)


# ============================================================
# CAUSAL SAR ROBUST Z
# ============================================================

sar_lookup = {}

for plot_id, group in sar.groupby("plot_id"):

    sar_lookup[plot_id] = (
        group[
            [
                "week_start",
                "vv_mean_db",
            ]
        ]
        .drop_duplicates(
            "week_start",
            keep="last"
        )
        .sort_values("week_start")
        .reset_index(drop=True)
    )


universe["sar_vv_robust_z_causal"] = np.nan
universe["sar_vv_robust_history_n"] = 0


print(
    "\nBuilding causal SAR robust-z..."
)


for index, row in universe.iterrows():

    plot_id = row["plot_id"]
    current_date = row["thermal_date"]

    if pd.isna(current_date):
        continue

    group = sar_lookup.get(plot_id)

    if group is None:
        continue

    # --------------------------------------------------------
    # Most recent weekly SAR observation at or before the
    # thermal observation date.
    # --------------------------------------------------------

    current_candidates = group[
        group["week_start"] <= current_date
    ]

    if current_candidates.empty:
        continue

    current_row = (
        current_candidates
        .sort_values("week_start")
        .iloc[-1]
    )

    current_vv = current_row["vv_mean_db"]

    if pd.isna(current_vv):
        continue

    # --------------------------------------------------------
    # STRICTLY PRIOR SAR HISTORY for the baseline.
    # --------------------------------------------------------

    prior = group[
        group["week_start"] < current_row["week_start"]
    ]

    values = prior[
        "vv_mean_db"
    ].to_numpy(dtype=float)

    values = values[
        np.isfinite(values)
    ]

    if len(values) < 5:
        continue

    med = np.median(values)
    mad_value = mad(values)

    universe.loc[
        index,
        "sar_vv_robust_history_n"
    ] = len(values)

    if (
        not np.isfinite(mad_value)
        or mad_value <= 0
    ):
        continue

    universe.loc[
        index,
        "sar_vv_robust_z_causal"
    ] = (
        current_vv - med
    ) / (
        MAD_SCALE * mad_value
    )


print(
    "\nBuilding causal SAR robust-z..."
)


for index, row in universe.iterrows():

    plot_id = row[
        "plot_id"
    ]

    current_date = row[
        "thermal_date"
    ]

    if pd.isna(
        current_date
    ):
        continue

    group = sar_lookup.get(
        plot_id
    )

    if group is None:
        continue

    prior = group[
        group[
            "week_start"
        ]
        < current_date
    ]

    if len(prior) < 5:
        continue

    values = prior[
        "vv_mean_db"
    ].to_numpy(
        dtype=float
    )

    values = values[
        np.isfinite(values)
    ]

    if len(values) < 5:
        continue

    med = np.median(
        values
    )

    mad_value = mad(
        values
    )

    universe.loc[
        index,
        "sar_vv_robust_z_causal"
    ] = (
        row.get(
            "sar_vv_recent",
            np.nan
        )
        - med
    ) / (
        MAD_SCALE
        * mad_value
    ) if (
        pd.notna(
            row.get(
                "sar_vv_recent",
                np.nan
            )
        )
        and pd.notna(
            mad_value
        )
        and mad_value > 0
    ) else np.nan

    universe.loc[
        index,
        "sar_vv_robust_history_n"
    ] = len(values)


# ============================================================
# MERGE CAUSAL THERMAL FEATURES
# ============================================================

causal_thermal = thermal[
    [
        "plot_id",
        "thermal_date",
        "thermal_stress_percentile_causal",
        "cwsi_relative_causal",
        "thermal_causal_history_n",
        "cwsi_causal_history_n",
        "cwsi_causal_vpd_bins",
    ]
].copy()


universe = universe.merge(
    causal_thermal,
    on=[
        "plot_id",
        "thermal_date",
    ],
    how="left",
    validate="one_to_one"
)


# ============================================================
# PRESERVE ORIGINAL / ARCHIVE VERSIONS
# ============================================================

original_columns = [
    (
        "thermal_stress_percentile",
        "thermal_stress_percentile_archive"
    ),

    (
        "cwsi_relative",
        "cwsi_relative_archive"
    ),

    (
        "sar_vv_robust_z",
        "sar_vv_robust_z_archive"
    ),
]

for old_name, archive_name in original_columns:

    if old_name in universe.columns:

        universe[
            archive_name
        ] = universe[
            old_name
        ]


# ============================================================
# REPLACE MODEL FEATURES WITH CAUSAL VERSIONS
# ============================================================

universe[
    "thermal_stress_percentile"
] = universe[
    "thermal_stress_percentile_causal"
]

universe[
    "cwsi_relative"
] = universe[
    "cwsi_relative_causal"
]

universe[
    "sar_vv_robust_z"
] = universe[
    "sar_vv_robust_z_causal"
]


# ============================================================
# AUDIT
# ============================================================

audit_rows = []


for feature, causal_feature in [

    (
        "thermal_stress_percentile",
        "thermal_stress_percentile_causal"
    ),

    (
        "cwsi_relative",
        "cwsi_relative_causal"
    ),

    (
        "sar_vv_robust_z",
        "sar_vv_robust_z_causal"
    ),

]:

    old = universe[
        f"{feature}_archive"
    ]

    new = universe[
        causal_feature
    ]

    audit_rows.append(
        {
            "feature":
                feature,

            "archive_non_null":
                int(
                    old.notna().sum()
                ),

            "causal_non_null":
                int(
                    new.notna().sum()
                ),

            "archive_coverage":
                float(
                    old.notna().mean()
                ),

            "causal_coverage":
                float(
                    new.notna().mean()
                ),
        }
    )


audit = pd.DataFrame(
    audit_rows
)


# ============================================================
# DATE-LEVEL CAUSAL AVAILABILITY
# ============================================================

causal_valid = pd.DataFrame(
    {
        "thermal_date":
            universe[
                "thermal_date"
            ],

        "cwsi":
            universe[
                "cwsi_relative"
            ].notna(),

        "thermal_percentile":
            universe[
                "thermal_stress_percentile"
            ].notna(),

        "sar_z":
            universe[
                "sar_vv_robust_z"
            ].notna(),
    }
)

date_summary = (
    causal_valid
    .groupby(
        "thermal_date"
    )
    .agg(
        cwsi_valid=(
            "cwsi",
            "sum"
        ),

        stress_percentile_valid=(
            "thermal_percentile",
            "sum"
        ),

        sar_z_valid=(
            "sar_z",
            "sum"
        ),
    )
    .reset_index()
)


# ============================================================
# PRINT
# ============================================================

print(
    "\n=========================================="
)

print(
    "CAUSAL NORMALIZATION AUDIT"
)

print(
    "=========================================="
)

print(
    audit.to_string(
        index=False
    )
)


print(
    "\nCausal feature availability:"
)

print(
    universe[
        [
            "thermal_stress_percentile",
            "cwsi_relative",
            "sar_vv_robust_z",
        ]
    ]
    .notna()
    .sum()
    .to_string()
)


print(
    "\nArchive feature availability:"
)

print(
    universe[
        [
            "thermal_stress_percentile_archive",
            "cwsi_relative_archive",
            "sar_vv_robust_z_archive",
        ]
    ]
    .notna()
    .sum()
    .to_string()
)


# ============================================================
# SAVE
# ============================================================

universe = universe.sort_values(
    [
        "plot_id",
        "thermal_date",
    ]
).reset_index(
    drop=True
)

universe.to_csv(
    OUT,
    index=False
)

audit.to_csv(
    AUDIT,
    index=False
)


print(
    "\nCausal feature universe:",
    OUT
)

print(
    "Audit:",
    AUDIT
)

print(
    "\nIMPORTANT:"
)

print(
    "The original archive-dependent variables have been "
    "preserved as *_archive columns."
)

print(
    "The three model feature names now contain causal versions."
)