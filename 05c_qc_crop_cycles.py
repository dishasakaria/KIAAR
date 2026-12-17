"""
======================================================================
KIAAR — STEP 05c
Crop-Cycle Quality Control / Evidence Classification
======================================================================

INPUT
-----
data/processed/crop_cycles_inferred_v4.csv

OUTPUT
------
1. data/processed/crop_cycles_qc.csv
2. data/processed/crop_cycles_gdd_ready.csv

PURPOSE
-------
05b reconstructed temporal crop cycles from weekly NDVI.

05c DOES NOT delete questionable cycles.

Instead, it adds evidence-based quality flags so that:

    strong evidence       -> validated / probable
    moderate evidence     -> uncertain but retained
    weak evidence         -> low-confidence but retained
    impossible chronology -> rejected

The objective is to preserve the maximum amount of useful information
without pretending that satellite-derived dates are ground truth.

IMPORTANT
---------
A "cycle onset" is NOT automatically an actual planting date.

For ratoon sugarcane:

    cycle_onset_date
        = observed/regression-derived regrowth onset

    planting_date_estimated
        = NaT

because the ratoon crop was not newly planted.

Only strong new-planting evidence is promoted to an estimated planting
date.

NO DATA IS SILENTLY DELETED.

Every original 05b record remains in crop_cycles_qc.csv.

The GDD-ready file contains the records that are scientifically
reasonable to use for physiological accumulation, but also retains
uncertainty/status columns.

======================================================================
"""

import os
import numpy as np
import pandas as pd


# ======================================================================
# PATHS
# ======================================================================

INPUT_PATH = (
    "data/processed/"
    "crop_cycles_inferred_v4.csv"
)

QC_OUTPUT_PATH = (
    "data/processed/"
    "crop_cycles_qc.csv"
)

GDD_OUTPUT_PATH = (
    "data/processed/"
    "crop_cycles_gdd_ready.csv"
)


# ======================================================================
# BIOLOGICAL / DATA QUALITY LIMITS
# ======================================================================

# These are NOT hard rejection thresholds.
# They are evidence flags.

VERY_SHORT_DAYS = 150

SHORT_CYCLE_DAYS = 240

VERY_LONG_DAYS = 600

MAX_REASONABLE_DAYS = 720


# ======================================================================
# EVIDENCE THRESHOLDS
# ======================================================================

HIGH_CONFIDENCE = "high"
MEDIUM_CONFIDENCE = "medium"
LOW_CONFIDENCE = "low"


# ======================================================================
# HELPERS
# ======================================================================

def is_finite(value):

    try:
        return np.isfinite(float(value))
    except Exception:
        return False


def safe_float(value):

    try:
        value = float(value)

        if np.isfinite(value):
            return value

    except Exception:
        pass

    return np.nan


def add_flag(flags, value):

    if value and value not in flags:
        flags.append(value)


# ======================================================================
# CLASSIFY INDIVIDUAL CYCLE
# ======================================================================

def classify_cycle(row):

    flags = []

    confidence = str(
        row.get(
            "confidence",
            "low"
        )
    ).lower()

    onset_type = str(
        row.get(
            "cycle_onset_type",
            ""
        )
    )

    planting_status = str(
        row.get(
            "planting_status",
            ""
        )
    )

    ratoon = bool(
        row.get(
            "ratoon_flag",
            False
        )
    )

    open_cycle = bool(
        row.get(
            "open_cycle",
            False
        )
    )

    duration = safe_float(
        row.get(
            "cycle_duration_days",
            np.nan
        )
    )

    growth = safe_float(
        row.get(
            "growth_signal",
            np.nan
        )
    )

    persistence = safe_float(
        row.get(
            "growth_persistence",
            np.nan
        )
    )

    onset_ndvi = safe_float(
        row.get(
            "establishment_ndvi",
            np.nan
        )
    )

    peak_ndvi = safe_float(
        row.get(
            "peak_ndvi_after_onset",
            np.nan
        )
    )

    ndvi_drop = safe_float(
        row.get(
            "harvest_ndvi_drop",
            np.nan
        )
    )

    pre_ndvi = safe_float(
        row.get(
            "preceding_ndvi",
            np.nan
        )
    )

    low_field_evidence = bool(
        row.get(
            "low_field_evidence",
            False
        )
    )

    preferred_window = bool(
        row.get(
            "preferred_planting_window",
            False
        )
    )

    # ==================================================================
    # 1. BASIC DATE / CHRONOLOGY CHECKS
    # ==================================================================

    onset = pd.to_datetime(
        row.get(
            "cycle_onset_date"
        ),
        errors="coerce",
    )

    harvest = pd.to_datetime(
        row.get(
            "harvest_date_estimated"
        ),
        errors="coerce",
    )

    if pd.isna(onset):

        add_flag(
            flags,
            "missing_cycle_onset"
        )

    if (
        pd.notna(onset)
        and pd.notna(harvest)
        and harvest <= onset
    ):

        add_flag(
            flags,
            "invalid_chronology"
        )

    # ==================================================================
    # 2. OPEN CYCLE
    # ==================================================================

    if open_cycle:

        add_flag(
            flags,
            "no_observed_harvest"
        )

    # ==================================================================
    # 3. SHORT CYCLE
    # ==================================================================

    if is_finite(duration):

        if duration < VERY_SHORT_DAYS:

            add_flag(
                flags,
                "very_short_cycle"
            )

        elif duration < SHORT_CYCLE_DAYS:

            add_flag(
                flags,
                "short_cycle"
            )

    # ==================================================================
    # 4. LONG CYCLE
    # ==================================================================

    if is_finite(duration):

        if duration > VERY_LONG_DAYS:

            add_flag(
                flags,
                "long_cycle"
            )

        if duration > MAX_REASONABLE_DAYS:

            add_flag(
                flags,
                "extremely_long_cycle"
            )

    # ==================================================================
    # 5. RATOON
    # ==================================================================

    if ratoon:

        add_flag(
            flags,
            "ratoon_cycle"
        )

        # Ratoon cycles should NOT be converted into new planting dates.

        if planting_status in (
            "probable_new_planting",
            "possible_new_planting",
        ):

            add_flag(
                flags,
                "planting_ratoon_conflict"
            )

    # ==================================================================
    # 6. NDVI EVIDENCE
    # ==================================================================

    if is_finite(growth):

        if growth >= 0.30:

            add_flag(
                flags,
                "strong_ndvi_growth"
            )

        elif growth >= 0.15:

            add_flag(
                flags,
                "moderate_ndvi_growth"
            )

        else:

            add_flag(
                flags,
                "weak_ndvi_growth"
            )

    if is_finite(persistence):

        if persistence >= 0.75:

            add_flag(
                flags,
                "strong_growth_persistence"
            )

        elif persistence >= 0.55:

            add_flag(
                flags,
                "acceptable_growth_persistence"
            )

        else:

            add_flag(
                flags,
                "weak_growth_persistence"
            )

    if (
        is_finite(peak_ndvi)
        and peak_ndvi >= 0.55
    ):

        add_flag(
            flags,
            "established_canopy_reached"
        )

    elif (
        is_finite(peak_ndvi)
        and peak_ndvi >= 0.40
    ):

        add_flag(
            flags,
            "moderate_canopy_reached"
        )

    else:

        add_flag(
            flags,
            "weak_canopy_evidence"
        )

    # ==================================================================
    # 7. PRE-ONSET NDVI
    # ==================================================================

    if is_finite(pre_ndvi):

        if pre_ndvi <= 0.20:

            add_flag(
                flags,
                "strong_low_pre_onset_signal"
            )

        elif pre_ndvi <= 0.30:

            add_flag(
                flags,
                "moderate_low_pre_onset_signal"
            )

        else:

            add_flag(
                flags,
                "crop_present_before_onset"
            )

    # ==================================================================
    # 8. NEW PLANTING EVIDENCE
    # ==================================================================

    strong_new_planting = (
        onset_type == "new_planting"
        and
        confidence == HIGH_CONFIDENCE
        and
        low_field_evidence
        and
        is_finite(growth)
        and
        growth >= 0.20
        and
        is_finite(persistence)
        and
        persistence >= 0.70
        and
        not ratoon
    )

    probable_new_planting = (
        onset_type == "new_planting"
        and
        confidence in (
            HIGH_CONFIDENCE,
            MEDIUM_CONFIDENCE,
        )
        and
        not ratoon
    )

    # ==================================================================
    # 9. HARVEST EVIDENCE
    # ==================================================================

    if is_finite(ndvi_drop):

        if ndvi_drop >= 0.30:

            add_flag(
                flags,
                "strong_harvest_signal"
            )

        elif ndvi_drop >= 0.20:

            add_flag(
                flags,
                "moderate_harvest_signal"
            )

        else:

            add_flag(
                flags,
                "weak_harvest_signal"
            )

    # ==================================================================
    # 10. DETERMINE QC STATUS
    # ==================================================================

    if "invalid_chronology" in flags:

        qc_status = "rejected"

        qc_reason = (
            "chronologically impossible"
        )

        use_for_gdd = False

    elif (
        "extremely_long_cycle"
        in flags
    ):

        qc_status = "uncertain"

        qc_reason = (
            "cycle duration exceeds "
            "reasonable range; retain "
            "for review"
        )

        use_for_gdd = True

    elif (
        "very_short_cycle"
        in flags
        and
        not ratoon
    ):

        qc_status = "uncertain"

        qc_reason = (
            "very short apparent cycle; "
            "may represent incomplete "
            "satellite transition"
        )

        use_for_gdd = True

    elif strong_new_planting:

        qc_status = "validated"

        qc_reason = (
            "strong satellite evidence "
            "for new establishment"
        )

        use_for_gdd = True

    elif ratoon and confidence == HIGH_CONFIDENCE:

        qc_status = "probable"

        qc_reason = (
            "strong ratoon/regrowth "
            "phenology"
        )

        use_for_gdd = True

    elif (
        probable_new_planting
        and
        confidence == HIGH_CONFIDENCE
    ):

        qc_status = "probable"

        qc_reason = (
            "probable new planting; "
            "ground date unavailable"
        )

        use_for_gdd = True

    elif (
        confidence == MEDIUM_CONFIDENCE
        and
        (
            "strong_ndvi_growth"
            in flags
            or
            "moderate_ndvi_growth"
            in flags
        )
    ):

        qc_status = "uncertain"

        qc_reason = (
            "usable phenological "
            "transition but planting "
            "status not confirmed"
        )

        use_for_gdd = True

    elif confidence == LOW_CONFIDENCE:

        qc_status = "low_confidence"

        qc_reason = (
            "weak satellite evidence; "
            "retained for future ground "
            "validation"
        )

        # Retain, but don't let this drive
        # the authoritative GDD series.

        use_for_gdd = False

    else:

        qc_status = "uncertain"

        qc_reason = (
            "insufficient evidence to "
            "confirm physical planting"
        )

        use_for_gdd = True

    # ==================================================================
    # 11. GDD START TYPE
    # ==================================================================

    if ratoon:

        gdd_start_type = (
            "ratoon_regrowth"
        )

    elif strong_new_planting:

        gdd_start_type = (
            "new_planting"
        )

    elif probable_new_planting:

        gdd_start_type = (
            "probable_new_planting"
        )

    elif onset_type == "uncertain_cycle_onset":

        gdd_start_type = (
            "uncertain_cycle_onset"
        )

    else:

        gdd_start_type = (
            "unknown"
        )

    # ==================================================================
    # 12. PLANTING DATE PROMOTION
    # ==================================================================

    if strong_new_planting:

        planting_date = onset

        planting_date_status = (
            "satellite_inferred_high_confidence"
        )

    elif probable_new_planting:

        planting_date = onset

        planting_date_status = (
            "satellite_inferred_probable"
        )

    elif ratoon:

        planting_date = pd.NaT

        planting_date_status = (
            "not_applicable_ratoon"
        )

    else:

        planting_date = pd.NaT

        planting_date_status = (
            "not_confirmed"
        )

    # ==================================================================
    # 13. OVERALL EVIDENCE SCORE
    # ==================================================================

    evidence_score = 0.0

    if confidence == HIGH_CONFIDENCE:
        evidence_score += 3.0

    elif confidence == MEDIUM_CONFIDENCE:
        evidence_score += 2.0

    else:
        evidence_score += 1.0

    if is_finite(growth):

        evidence_score += min(
            max(growth, 0) * 4,
            2.0,
        )

    if is_finite(persistence):

        evidence_score += min(
            max(persistence, 0) * 2,
            2.0,
        )

    if low_field_evidence:

        evidence_score += 1.0

    if preferred_window:

        evidence_score += 0.5

    if is_finite(ndvi_drop):

        evidence_score += min(
            max(ndvi_drop, 0) * 2,
            1.0,
        )

    # Penalize but DON'T discard short cycles.

    if (
        "short_cycle"
        in flags
    ):

        evidence_score -= 0.75

    if (
        "very_short_cycle"
        in flags
    ):

        evidence_score -= 1.5

    evidence_score = max(
        0.0,
        round(
            evidence_score,
            3,
        ),
    )

    return {
        "qc_status":
            qc_status,

        "qc_reason":
            qc_reason,

        "qc_flags":
            ";".join(flags)
            if flags
            else "none",

        "cycle_use_for_gdd":
            use_for_gdd,

        "gdd_start_type":
            gdd_start_type,

        "planting_date_qc":
            planting_date,

        "planting_date_qc_status":
            planting_date_status,

        "evidence_score_qc":
            evidence_score,

        "has_harvest_evidence":
            pd.notna(harvest),

        "is_short_cycle":
            (
                is_finite(duration)
                and
                duration < SHORT_CYCLE_DAYS
            ),

        "is_very_short_cycle":
            (
                is_finite(duration)
                and
                duration < VERY_SHORT_DAYS
            ),

        "is_long_cycle":
            (
                is_finite(duration)
                and
                duration > VERY_LONG_DAYS
            ),

        "requires_ground_validation":
            (
                qc_status
                in (
                    "uncertain",
                    "low_confidence",
                )
            ),

        "ground_validation_priority":
            (
                "high"
                if (
                    qc_status
                    == "validated"
                    or
                    (
                        ratoon
                        and
                        confidence
                        == HIGH_CONFIDENCE
                    )
                )
                else
                "medium"
                if qc_status
                == "probable"
                else
                "low"
            ),
    }


# ======================================================================
# MAIN
# ======================================================================

def main():

    print("=" * 76)
    print(
        "KIAAR — STEP 05c"
    )
    print(
        "Crop-Cycle Quality Control"
    )
    print("=" * 76)

    if not os.path.exists(
        INPUT_PATH
    ):

        raise FileNotFoundError(
            f"\nInput not found:\n"
            f"{INPUT_PATH}\n"
            f"\nRun 05b first."
        )

    print(
        f"\nLoading:\n{INPUT_PATH}"
    )

    df = pd.read_csv(
        INPUT_PATH,
        low_memory=False,
    )

    print(
        f"Input records: "
        f"{len(df)}"
    )

    print(
        f"Input plots: "
        f"{df['plot_id'].nunique()}"
    )

    # --------------------------------------------------------------
    # Preserve original data.
    # --------------------------------------------------------------

    qc_records = []

    for _, row in df.iterrows():

        qc = classify_cycle(
            row
        )

        combined = row.to_dict()

        combined.update(
            qc
        )

        qc_records.append(
            combined
        )

    result = pd.DataFrame(
        qc_records
    )

    # --------------------------------------------------------------
    # Date handling.
    # --------------------------------------------------------------

    date_columns = [
        "cycle_onset_date",
        "cycle_onset_lower",
        "cycle_onset_upper",
        "harvest_date_estimated",
        "planting_date_estimated",
        "planting_date_lower",
        "planting_date_upper",
        "planting_date_qc",
    ]

    for column in date_columns:

        if column in result.columns:

            result[
                column
            ] = pd.to_datetime(
                result[column],
                errors="coerce",
            )

    # --------------------------------------------------------------
    # Keep every input record.
    # --------------------------------------------------------------

    assert len(result) == len(df)

    # --------------------------------------------------------------
    # Sort.
    # --------------------------------------------------------------

    result = result.sort_values(
        [
            "plot_id",
            "cycle_onset_date",
        ],
        na_position="last",
    ).reset_index(
        drop=True
    )

    # --------------------------------------------------------------
    # Save complete QC dataset.
    # --------------------------------------------------------------

    result.to_csv(
        QC_OUTPUT_PATH,
        index=False,
        date_format="%Y-%m-%d",
    )

    # ==================================================================
    # GDD READY DATASET
    # ==================================================================

    # IMPORTANT:
    #
    # We don't throw away uncertain records from the scientific archive.
    #
    # We create a controlled working dataset for GDD.
    #
    # High/medium confidence physiological transitions are retained.
    # Very weak records are excluded from authoritative GDD starts,
    # but remain in the QC file.
    #
    # Ratoon cycles remain because their physiological clock DOES restart
    # after harvest/regrowth even though they are not new plantings.

    gdd_ready = result[
        result[
            "cycle_use_for_gdd"
        ]
        == True
    ].copy()

    # Remove records with no usable onset.

    gdd_ready = gdd_ready[
        gdd_ready[
            "cycle_onset_date"
        ].notna()
    ].copy()

    # --------------------------------------------------------------
    # Assign GDD priority.
    # --------------------------------------------------------------

    def gdd_priority(row):

        if row[
            "qc_status"
        ] == "validated":

            return "high"

        if row[
            "qc_status"
        ] == "probable":

            return "medium"

        return "low"

    gdd_ready[
        "gdd_priority"
    ] = gdd_ready.apply(
        gdd_priority,
        axis=1,
    )

    # --------------------------------------------------------------
    # Don't pretend an uncertain date is exact.
    # --------------------------------------------------------------

    gdd_ready[
        "gdd_date_uncertainty_days"
    ] = np.nan

    gdd_ready.loc[
        gdd_ready[
            "cycle_onset_lower"
        ].notna()
        &
        gdd_ready[
            "cycle_onset_upper"
        ].notna(),
        "gdd_date_uncertainty_days",
    ] = (
        (
            gdd_ready[
                "cycle_onset_upper"
            ]
            -
            gdd_ready[
                "cycle_onset_lower"
            ]
        ).dt.days
        / 2
    )

    gdd_ready.to_csv(
        GDD_OUTPUT_PATH,
        index=False,
        date_format="%Y-%m-%d",
    )

    # ==================================================================
    # VALIDATION
    # ==================================================================

    print()
    print("=" * 76)
    print("VALIDATION")
    print("=" * 76)

    print(
        f"✓ Original records retained: "
        f"{len(result)}"
    )

    print(
        f"✓ QC records: "
        f"{len(result)}"
    )

    print(
        f"✓ GDD-ready records: "
        f"{len(gdd_ready)}"
    )

    print(
        f"✓ Plots in QC dataset: "
        f"{result['plot_id'].nunique()}"
    )

    print(
        f"✓ Plots in GDD dataset: "
        f"{gdd_ready['plot_id'].nunique()}"
    )

    # ==================================================================
    # SUMMARY
    # ==================================================================

    print()
    print("=" * 76)
    print("QC STATUS")
    print("=" * 76)

    print(
        result[
            "qc_status"
        ]
        .value_counts(
            dropna=False
        )
    )

    print()
    print(
        "Cycle type:"
    )

    print(
        result[
            "cycle_onset_type"
        ]
        .value_counts(
            dropna=False
        )
    )

    print()
    print(
        "GDD start type:"
    )

    print(
        result[
            "gdd_start_type"
        ]
        .value_counts(
            dropna=False
        )
    )

    print()
    print(
        "Ground-validation requirement:"
    )

    print(
        result[
            "requires_ground_validation"
        ]
        .value_counts(
            dropna=False
        )
    )

    print()
    print(
        "Short cycles:"
    )

    print(
        f"  < {SHORT_CYCLE_DAYS} days: "
        f"{int(result['is_short_cycle'].sum())}"
    )

    print(
        f"  < {VERY_SHORT_DAYS} days: "
        f"{int(result['is_very_short_cycle'].sum())}"
    )

    print()
    print(
        "These cycles are FLAGGED, not deleted."
    )

    print()
    print(
        "New planting dates promoted:"
    )

    promoted = result[
        result[
            "planting_date_qc"
        ].notna()
    ]

    print(
        len(promoted)
    )

    print()
    print(
        "Ratoon/regrowth cycles retained:"
    )

    print(
        int(
            (
                result[
                    "gdd_start_type"
                ]
                == "ratoon_regrowth"
            ).sum()
        )
    )

    print()
    print(
        "Low-confidence records retained "
        "in QC archive:"
    )

    print(
        int(
            (
                result[
                    "qc_status"
                ]
                == "low_confidence"
            ).sum()
        )
    )

    print()
    print("=" * 76)
    print("FILES WRITTEN")
    print("=" * 76)

    print(
        f"\nFULL QC ARCHIVE:\n"
        f"{QC_OUTPUT_PATH}"
    )

    print(
        f"\nGDD WORKING DATASET:\n"
        f"{GDD_OUTPUT_PATH}"
    )

    print()
    print("=" * 76)

    print(
        "NEXT STEP:"
    )

    print(
        "Do NOT overwrite the QC archive."
    )

    print(
        "Step 06 should use crop_cycles_gdd_ready.csv "
        "to reset GDD at inferred physiological cycle onset."
    )

    print(
        "Actual planting dates remain explicitly "
        "distinguished from ratoon/regrowth onsets."
    )

    print("=" * 76)


if __name__ == "__main__":
    main()