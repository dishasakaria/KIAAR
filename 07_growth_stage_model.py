"""
======================================================================
KIAAR — STEP 07
Cycle-aware Sugarcane Growth Stage Model
======================================================================

Uses:
    - days_since_cycle_onset
    - cycle_onset_type
    - cycle_qc_status
    - gdd_accumulated
    - ndvi_filled
    - cycle_effective_end_date / harvest date when available

Purpose:
    Classify physiological sugarcane growth stage while preserving
    uncertainty from satellite-derived crop-cycle reconstruction.

Stages:
    Germination
    Tillering
    Grand Growth
    Maturity

Agronomic day ranges used as PRIORS:

    Germination: 0–35 days
    Tillering:   36–100 days
    Grand Growth:101–270 days
    Maturity:    271+ days / late-cycle

IMPORTANT:
-----------
Days are no longer measured from January 1.

They are measured from:

    cycle_onset_date

This is critical because Step 06 now produces physiological
cycle-aware GDD.

GDD is used as a secondary thermal corroboration rather than forcing
the crop into an arbitrary GDD threshold.

NDVI is also used as a corroborating signal.

The model deliberately reports disagreement rather than silently
overriding one source with another.

No planting date is invented for ratoon cycles.
"""

import os

import numpy as np
import pandas as pd


# ======================================================================
# PATH
# ======================================================================

MASTER_PATH = (
    "data/processed/master_daily.csv"
)


# ======================================================================
# AGRONOMIC PHENOLOGY WINDOWS
# ======================================================================

# These are broad stage priors rather than rigid biological boundaries.

STAGE_DAY_RANGES = {
    "Germination": (0, 36),
    "Tillering": (36, 101),
    "Grand Growth": (101, 271),
    "Maturity": (271, float("inf")),
}

STAGE_CODES = {
    "Germination": 1,
    "Tillering": 2,
    "Grand Growth": 3,
    "Maturity": 4,
}


# ======================================================================
# NDVI SIGNALS
# ======================================================================

# NDVI should NOT be used as a hard stage classifier because regional,
# soil, cloud and canopy variation can shift values.

NDVI_BANDS = {

    "Germination": {
        "normal_max": 0.40,
    },

    "Tillering": {
        "normal_min": 0.25,
        "normal_max": 0.70,
    },

    "Grand Growth": {
        "normal_min": 0.45,
    },

    "Maturity": {
        # No hard fixed band.
        # We instead look for stabilization or decline.
        "normal_min": 0.25,
    },
}


# ======================================================================
# GDD SIGNAL
# ======================================================================

# These are NOT hard physiological thresholds.
#
# They are used only as relative corroboration because the current
# KIAAR cycle dates are partly inferred from Sentinel-2.

GDD_MIN_USEFUL = {
    "Germination": 0,
    "Tillering": 300,
    "Grand Growth": 1200,
    "Maturity": 3000,
}


# ======================================================================
# REQUIRED COLUMNS
# ======================================================================

REQUIRED_COLUMNS = [
    "plot_id",
    "date",

    "cycle_id",
    "cycle_number",
    "cycle_onset_date",

    "cycle_type",
    "cycle_qc_status",

    "gdd_daily",
    "gdd_accumulated",
    "days_since_cycle_onset",

    "ndvi_filled",
]


# ======================================================================
# LOAD
# ======================================================================

def load_data():

    print(
        "Loading master_daily.csv..."
    )

    df = pd.read_csv(
        MASTER_PATH,
        parse_dates=["date"],
        low_memory=False,
    )

    missing = [
        c
        for c in REQUIRED_COLUMNS
        if c not in df.columns
    ]

    if missing:

        raise RuntimeError(
            "07 requires these columns, but they "
            "are missing:\n"
            + "\n".join(missing)
        )

    df["plot_id"] = (
        df["plot_id"]
        .astype(str)
    )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce",
    )

    numeric_columns = [
        "gdd_daily",
        "gdd_accumulated",
        "days_since_cycle_onset",
        "ndvi_filled",
    ]

    for column in numeric_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    return df


# ======================================================================
# DAY-BASED PRIOR
# ======================================================================

def stage_from_day(days):

    if pd.isna(days):

        return "Unassigned"

    days = float(days)

    if days < 0:

        return "Unassigned"

    if days < 36:

        return "Germination"

    if days < 101:

        return "Tillering"

    if days < 271:

        return "Grand Growth"

    return "Maturity"


# ======================================================================
# GDD CORROBORATION
# ======================================================================

def gdd_supports_stage(
    stage,
    gdd,
):

    if pd.isna(gdd):

        return False

    threshold = (
        GDD_MIN_USEFUL
        .get(
            stage,
            0,
        )
    )

    return (
        gdd >= threshold
    )


# ======================================================================
# NDVI SUPPORT
# ======================================================================

def ndvi_supports_stage(
    stage,
    ndvi,
):

    if pd.isna(ndvi):

        return False

    ndvi = float(ndvi)

    if stage == "Germination":

        return ndvi <= 0.40

    if stage == "Tillering":

        return (
            0.25
            <= ndvi
            <= 0.70
        )

    if stage == "Grand Growth":

        return ndvi >= 0.45

    if stage == "Maturity":

        return ndvi >= 0.25

    return False


# ======================================================================
# NDVI DIRECTION
# ======================================================================

def calculate_ndvi_direction(
    df,
):

    # Calculate 30-day change within each physiological cycle.
    #
    # We use a rolling date-based approach instead of comparing
    # adjacent rows blindly.

    df = df.sort_values(
        [
            "plot_id",
            "cycle_id",
            "date",
        ]
    ).copy()

    df[
        "ndvi_30d_change"
    ] = np.nan

    for cycle_id, group in df[
        df["cycle_id"].notna()
    ].groupby(
        "cycle_id"
    ):

        group = group.sort_values(
            "date"
        )

        series = (
            group.set_index(
                "date"
            )[
                "ndvi_filled"
            ]
        )

        shifted = series.reindex(
            series.index
            - pd.Timedelta(
                days=30
            ),
            method="nearest",
        )

        # Only retain relatively local comparisons.
        # pandas nearest does not expose distance directly, so use
        # an explicit 21-day tolerance through a merge-asof approach.

        left = (
            group[
                [
                    "date",
                    "ndvi_filled",
                ]
            ]
            .sort_values("date")
        )

        right = (
            group[
                [
                    "date",
                    "ndvi_filled",
                ]
            ]
            .sort_values("date")
            .rename(
                columns={
                    "date":
                        "reference_date",
                    "ndvi_filled":
                        "reference_ndvi",
                }
            )
        )

        left_lookup = left.copy()

        left_lookup[
            "target_date"
        ] = (
            left_lookup[
                "date"
            ]
            - pd.Timedelta(
                days=30
            )
        )

        merged = pd.merge_asof(
            left_lookup.sort_values(
                "target_date"
            ),
            right.sort_values(
                "reference_date"
            ),
            left_on="target_date",
            right_on="reference_date",
            direction="nearest",
            tolerance=pd.Timedelta(
                days=14
            ),
        )

        merged[
            "ndvi_change"
        ] = (
            merged[
                "ndvi_filled"
            ]
            -
            merged[
                "reference_ndvi"
            ]
        )

        for _, row in merged.iterrows():

            idx = row.name

            # Map back using date.
            matches = df.index[
                (
                    df[
                        "cycle_id"
                    ]
                    == cycle_id
                )
                &
                (
                    df[
                        "date"
                    ]
                    == row[
                        "date"
                    ]
                )
            ]

            if len(matches):

                value = row[
                    "ndvi_change"
                ]

                if pd.notna(value):

                    df.loc[
                        matches[0],
                        "ndvi_30d_change"
                    ] = value

    return df


# ======================================================================
# CLASSIFICATION
# ======================================================================

def classify_row(row):

    days = row[
        "days_since_cycle_onset"
    ]

    gdd = row[
        "gdd_accumulated"
    ]

    ndvi = row[
        "ndvi_filled"
    ]

    cycle_id = row[
        "cycle_id"
    ]

    if pd.isna(cycle_id):

        return (
            "Unassigned",
            0,
            "no_cycle",
        )

    base_stage = stage_from_day(
        days
    )

    if base_stage == "Unassigned":

        return (
            "Unassigned",
            0,
            "no_cycle_age",
        )

    # --------------------------------------------------------------
    # Stage support
    # --------------------------------------------------------------

    gdd_support = gdd_supports_stage(
        base_stage,
        gdd,
    )

    ndvi_support = ndvi_supports_stage(
        base_stage,
        ndvi,
    )

    # --------------------------------------------------------------
    # NDVI direction.
    # --------------------------------------------------------------

    ndvi_change = row.get(
        "ndvi_30d_change",
        np.nan,
    )

    # --------------------------------------------------------------
    # Default:
    #
    # Day-based stage is PRIMARY because we have reliable
    # cycle-relative age, while GDD/NDVI are corroborating signals.
    # --------------------------------------------------------------

    stage = base_stage

    # --------------------------------------------------------------
    # Confidence logic
    # --------------------------------------------------------------

    evidence = []

    if gdd_support:
        evidence.append(
            "GDD_support"
        )

    if ndvi_support:
        evidence.append(
            "NDVI_support"
        )

    # --------------------------------------------------------------
    # Early-stage NDVI contradiction.
    # --------------------------------------------------------------

    if (
        base_stage == "Germination"
        and
        pd.notna(ndvi)
        and
        ndvi > 0.60
    ):

        disagreement = (
            "early_high_NDVI"
        )

    elif (
        base_stage
        == "Tillering"
        and
        pd.notna(ndvi)
        and
        ndvi < 0.10
    ):

        disagreement = (
            "tillering_very_low_NDVI"
        )

    elif (
        base_stage
        == "Grand Growth"
        and
        pd.notna(ndvi)
        and
        ndvi < 0.20
    ):

        disagreement = (
            "grand_growth_very_low_NDVI"
        )

    elif (
        base_stage
        == "Maturity"
        and
        pd.notna(ndvi)
        and
        ndvi < 0.10
    ):

        disagreement = (
            "maturity_extreme_NDVI"
        )

    else:

        disagreement = "none"

    # --------------------------------------------------------------
    # Mature-stage refinement.
    #
    # A crop may reach high NDVI well before maturity, so high NDVI
    # alone must NEVER force maturity.
    # --------------------------------------------------------------

    if (
        base_stage == "Maturity"
        and
        pd.notna(ndvi_change)
        and
        ndvi_change > 0.08
    ):

        disagreement = (
            "maturity_NDVI_still_increasing"
        )

    # --------------------------------------------------------------
    # Cycle quality.
    # --------------------------------------------------------------

    qc_status = str(
        row[
            "cycle_qc_status"
        ]
    )

    if qc_status == "validated":

        confidence = "high"

    elif qc_status == "probable":

        confidence = "medium"

    else:

        confidence = "low"

    # More corroboration improves confidence.
    if (
        len(evidence) >= 2
        and confidence == "medium"
    ):

        confidence = "high"

    return (
        stage,
        STAGE_CODES[
            stage
        ],
        confidence,
        disagreement,
    )


# ======================================================================
# MAIN
# ======================================================================

def main():

    print("=" * 76)
    print(
        "KIAAR — STEP 07"
    )
    print(
        "Cycle-aware Sugarcane Growth Stage Model"
    )
    print("=" * 76)

    df = load_data()

    print(
        f"Rows: {len(df):,}"
    )

    print(
        f"Plots: {df['plot_id'].nunique()}"
    )

    print(
        f"Cycle-assigned rows: "
        f"{df['cycle_id'].notna().sum():,}"
    )

    # --------------------------------------------------------------
    # NDVI trend.
    # --------------------------------------------------------------

    print(
        "\nCalculating NDVI temporal signal..."
    )

    df = calculate_ndvi_direction(
        df
    )

    # --------------------------------------------------------------
    # Apply classifier.
    # --------------------------------------------------------------

    print(
        "Classifying growth stages..."
    )

    classifications = []

    for _, row in df.iterrows():

        result = classify_row(
            row
        )

        # Result can be either 3 or 4 values.
        if len(result) == 3:

            stage, code, reason = result

            classifications.append(
                (
                    stage,
                    code,
                    "low",
                    reason,
                )
            )

        else:

            stage, code, confidence, reason = result

            classifications.append(
                (
                    stage,
                    code,
                    confidence,
                    reason,
                )
            )

    df[
        [
            "growth_stage",
            "growth_stage_code",
            "growth_stage_confidence",
            "growth_stage_disagreement",
        ]
    ] = pd.DataFrame(
        classifications,
        index=df.index,
    )

    # --------------------------------------------------------------
    # Human-readable stage disagreement.
    # --------------------------------------------------------------

    df[
        "ndvi_stage_disagreement"
    ] = (
        df[
            "growth_stage_disagreement"
        ]
        != "none"
    )

    # --------------------------------------------------------------
    # Physiological day/GDD diagnostic.
    # --------------------------------------------------------------

    df[
        "stage_age_days"
    ] = df[
        "days_since_cycle_onset"
    ]

    # --------------------------------------------------------------
    # Save.
    # --------------------------------------------------------------

    df.to_csv(
        MASTER_PATH,
        index=False,
        date_format="%Y-%m-%d",
    )

    print()
    print(
        f"Wrote growth-stage fields back into:\n"
        f"{MASTER_PATH}"
    )

    # ==================================================================
    # VALIDATION
    # ==================================================================

    print()
    print("=" * 76)
    print(
        "GROWTH-STAGE VALIDATION"
    )
    print("=" * 76)

    print()
    print(
        "-- Stage distribution --"
    )

    print(
        df[
            "growth_stage"
        ]
        .value_counts(
            dropna=False
        )
    )

    print()
    print(
        "-- Stage distribution for assigned cycles only --"
    )

    assigned = df[
        df[
            "cycle_id"
        ].notna()
    ]

    print(
        assigned[
            "growth_stage"
        ]
        .value_counts(
            dropna=False
        )
    )

    print()
    print(
        "-- Stage confidence --"
    )

    print(
        df[
            "growth_stage_confidence"
        ]
        .value_counts(
            dropna=False
        )
    )

    # --------------------------------------------------------------
    # GDD at boundaries.
    # --------------------------------------------------------------

    print()
    print(
        "-- GDD at stage-age boundaries --"
    )

    boundaries = {
        "Germination end": 35,
        "Tillering end": 100,
        "Grand Growth end": 270,
    }

    for label, boundary in boundaries.items():

        subset = assigned[
            assigned[
                "days_since_cycle_onset"
            ].between(
                boundary - 1,
                boundary + 1,
            )
        ]

        values = subset[
            "gdd_accumulated"
        ].dropna()

        if len(values):

            print(
                f"{label} "
                f"(~day {boundary}): "
                f"mean GDD = "
                f"{values.mean():.0f}, "
                f"range = "
                f"{values.min():.0f}-"
                f"{values.max():.0f}, "
                f"n = {len(values)}"
            )

        else:

            print(
                f"{label}: no data"
            )

    # --------------------------------------------------------------
    # NDVI disagreement.
    # --------------------------------------------------------------

    print()
    print(
        "-- NDVI/stage disagreement --"
    )

    disagreement = assigned[
        "ndvi_stage_disagreement"
    ]

    rate = (
        disagreement.mean()
        * 100
        if len(disagreement)
        else 0
    )

    print(
        f"{rate:.1f}% of cycle-assigned "
        "rows carry an NDVI/stage QA flag."
    )

    print(
        "This is a diagnostic signal, "
        "not an automatic error."
    )

    # --------------------------------------------------------------
    # Stage-specific disagreement.
    # --------------------------------------------------------------

    print()
    print(
        "-- Disagreement by stage --"
    )

    print(
        pd.crosstab(
            assigned[
                "growth_stage"
            ],
            assigned[
                "ndvi_stage_disagreement"
            ],
            normalize="index",
        )
        .round(3)
    )

    # --------------------------------------------------------------
    # Cycle type × growth stage.
    # --------------------------------------------------------------

    print()
    print(
        "-- Cycle type × growth stage --"
    )

    print(
        pd.crosstab(
            assigned[
                "cycle_type"
            ],
            assigned[
                "growth_stage"
            ],
        )
    )

    # --------------------------------------------------------------
    # Plots with highest disagreement.
    # --------------------------------------------------------------

    print()
    print(
        "-- Plots with highest NDVI/stage "
        "disagreement rates --"
    )

    plot_disagreement = (
        assigned
        .groupby(
            "plot_id"
        )[
            "ndvi_stage_disagreement"
        ]
        .agg(
            [
                "mean",
                "count",
            ]
        )
        .sort_values(
            "mean",
            ascending=False,
        )
        .head(15)
    )

    plot_disagreement[
        "mean"
    ] *= 100

    print(
        plot_disagreement.round(1)
    )

    print()
    print("=" * 76)
    print(
        "STEP 07 COMPLETED"
    )
    print("=" * 76)

    print(
        "Primary stage clock:"
    )

    print(
        "  days_since_cycle_onset"
    )

    print(
        "Corroborating signals:"
    )

    print(
        "  gdd_accumulated"
    )

    print(
        "  ndvi_filled"
    )

    print(
        "  ndvi_30d_change"
    )

    print()
    print(
        "Growth-stage disagreement is retained "
        "for QA rather than silently corrected."
    )


if __name__ == "__main__":
    main()