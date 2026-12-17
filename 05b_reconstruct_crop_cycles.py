"""
======================================================================
KIAAR — STEP 05b
Sequential Crop-Cycle Reconstruction
======================================================================

INPUT
-----
data/processed/ndvi_ndwi_weekly_phenology.csv

OUTPUT
------
data/processed/crop_cycles_inferred_v4.csv

IMPORTANT
---------
This script reconstructs crop cycles sequentially for each plot.

It does NOT independently pair every detected onset with every
detected harvest. That older strategy could produce overlapping
cycles.

The temporal model is:

    crop establishment/regrowth
              ↓
        active crop cycle
              ↓
           harvest
              ↓
        next crop cycle
              ↓
           harvest
              ↓
             ...

An NDVI transition is NOT automatically considered a physical
planting date.

Cycle onset is classified as:

    new_planting
    ratoon_regrowth
    uncertain_cycle_onset
    pre_existing_crop
    open_cycle

For ratoon cycles, planting_date_estimated remains empty.

The satellite-derived onset date has uncertainty because observations
are weekly. A ± temporal uncertainty window is retained.

======================================================================
"""

import os
import numpy as np
import pandas as pd


# ======================================================================
# FILES
# ======================================================================

INPUT_PATH = (
    "data/processed/"
    "ndvi_ndwi_weekly_phenology.csv"
)

OUTPUT_PATH = (
    "data/processed/"
    "crop_cycles_inferred_v4.csv"
)


# ======================================================================
# TEMPORAL SETTINGS
# ======================================================================

WEEK_DAYS = 7

SMOOTHING_WINDOW = 3

MAX_INTERPOLATION_WEEKS = 2

# Minimum plausible sugarcane cycle.
MIN_CYCLE_DAYS = 240

# Maximum retained cycle.
MAX_CYCLE_DAYS = 720

# Minimum time after harvest before accepting a new onset.
MIN_POST_HARVEST_DAYS = 21


# ======================================================================
# NDVI SETTINGS
# ======================================================================

LOW_NDVI = 0.25

ESTABLISHED_NDVI = 0.35

MATURE_NDVI = 0.55

MIN_GROWTH = 0.15

STRONG_GROWTH = 0.25

MIN_PERSISTENCE = 0.55

ESTABLISHMENT_WEEKS = 10


# ======================================================================
# HARVEST SETTINGS
# ======================================================================

HARVEST_PRE_NDVI = 0.50

HARVEST_DROP = 0.20

HARVEST_POST_MAX_NDVI = 0.45

MIN_HARVEST_SPACING_DAYS = 150


# ======================================================================
# PLANTING-SEASON PRIOR
# ======================================================================

PREFERRED_MONTHS = {
    "early": [1, 2, 3],
    "adsali": [7, 8],
    "pre_seasonal": [10, 11, 12],
}


# ======================================================================
# HELPERS
# ======================================================================

def safe_mean(values):

    arr = np.asarray(
        values,
        dtype=float,
    )

    arr = arr[np.isfinite(arr)]

    if len(arr) == 0:
        return np.nan

    return float(np.mean(arr))


def safe_max(values):

    arr = np.asarray(
        values,
        dtype=float,
    )

    arr = arr[np.isfinite(arr)]

    if len(arr) == 0:
        return np.nan

    return float(np.max(arr))


def classify_season(date):

    month = pd.Timestamp(date).month

    for name, months in PREFERRED_MONTHS.items():

        if month in months:
            return name

    return "outside_preferred_window"


def expected_cycle_months(season):

    if season == "early":
        return 12.0

    if season == "adsali":
        return 18.0

    if season == "pre_seasonal":
        return 14.0

    return np.nan


def combine_confidence(a, b):

    rank = {
        "low": 1,
        "medium": 2,
        "high": 3,
    }

    reverse = {
        1: "low",
        2: "medium",
        3: "high",
    }

    value = min(
        rank.get(a, 1),
        rank.get(b, 1),
    )

    return reverse[value]


# ======================================================================
# PREPARE WEEKLY SERIES
# ======================================================================

def prepare_series(plot_df):

    df = plot_df.copy()

    df["week_start"] = pd.to_datetime(
        df["week_start"],
        errors="coerce",
    )

    df["ndvi_mean"] = pd.to_numeric(
        df["ndvi_mean"],
        errors="coerce",
    )

    df = df.dropna(
        subset=["week_start"]
    )

    df.loc[
        ~df["ndvi_mean"].between(-1, 1),
        "ndvi_mean",
    ] = np.nan

    df = (
        df.sort_values("week_start")
        .drop_duplicates(
            "week_start",
            keep="first",
        )
    )

    if df.empty:
        return df

    full_dates = pd.date_range(
        start=df["week_start"].min(),
        end=df["week_start"].max(),
        freq="7D",
    )

    df = (
        df.set_index("week_start")
        .reindex(full_dates)
    )

    df.index.name = "week_start"

    df["ndvi_interpolated"] = (
        df["ndvi_mean"]
        .interpolate(
            method="linear",
            limit=MAX_INTERPOLATION_WEEKS,
            limit_area="inside",
        )
    )

    df["ndvi_smooth"] = (
        df["ndvi_interpolated"]
        .rolling(
            SMOOTHING_WINDOW,
            center=True,
            min_periods=1,
        )
        .median()
    )

    return df.reset_index()


# ======================================================================
# HARVEST DETECTION
# ======================================================================

def detect_harvests(df):

    ndvi = df[
        "ndvi_smooth"
    ].to_numpy(dtype=float)

    dates = df[
        "week_start"
    ].to_numpy()

    candidates = []

    for i in range(
        4,
        len(df) - 4,
    ):

        before = ndvi[
            i - 4:i
        ]

        after = ndvi[
            i:i + 4
        ]

        before_mean = safe_mean(
            before
        )

        after_mean = safe_mean(
            after
        )

        if (
            np.isnan(before_mean)
            or np.isnan(after_mean)
        ):
            continue

        drop = (
            before_mean
            - after_mean
        )

        if before_mean < HARVEST_PRE_NDVI:
            continue

        if drop < HARVEST_DROP:
            continue

        if after_mean > HARVEST_POST_MAX_NDVI:
            continue

        candidates.append(
            {
                "date":
                    pd.Timestamp(
                        dates[i]
                    ),
                "before_ndvi":
                    float(before_mean),
                "after_ndvi":
                    float(after_mean),
                "drop":
                    float(drop),
                "index":
                    i,
            }
        )

    # --------------------------------------------------------------
    # Consolidate nearby harvest detections.
    # Keep only the strongest drop.
    # --------------------------------------------------------------

    result = []

    for event in candidates:

        if not result:

            result.append(event)

            continue

        gap = (
            event["date"]
            - result[-1]["date"]
        ).days

        if gap < MIN_HARVEST_SPACING_DAYS:

            if (
                event["drop"]
                >
                result[-1]["drop"]
            ):

                result[-1] = event

        else:

            result.append(event)

    return result


# ======================================================================
# ONSET DETECTION
# ======================================================================

def detect_onset_candidates(
    df,
    start_index=0,
):

    ndvi = df[
        "ndvi_smooth"
    ].to_numpy(dtype=float)

    dates = df[
        "week_start"
    ].to_numpy()

    candidates = []

    for i in range(
        max(2, start_index),
        len(df) - ESTABLISHMENT_WEEKS,
    ):

        start_ndvi = ndvi[i]

        if not np.isfinite(start_ndvi):
            continue

        # ----------------------------------------------------------
        # An already-established crop is not a new onset.
        # ----------------------------------------------------------

        if start_ndvi > ESTABLISHED_NDVI:
            continue

        future = ndvi[
            i + 1:
            i + 1 + ESTABLISHMENT_WEEKS
        ]

        valid = future[
            np.isfinite(future)
        ]

        if len(valid) < 6:
            continue

        peak = safe_max(valid)

        if np.isnan(peak):
            continue

        growth = (
            peak
            - start_ndvi
        )

        if growth < MIN_GROWTH:
            continue

        # ----------------------------------------------------------
        # Growth persistence.
        # ----------------------------------------------------------

        positive = 0
        comparisons = 0
        previous = start_ndvi

        for value in valid:

            comparisons += 1

            if value > previous:
                positive += 1

            previous = value

        if comparisons == 0:
            continue

        persistence = (
            positive
            / comparisons
        )

        if persistence < MIN_PERSISTENCE:
            continue

        # ----------------------------------------------------------
        # Previous NDVI.
        # ----------------------------------------------------------

        preceding = ndvi[
            max(0, i - 8):
            i
        ]

        preceding_mean = safe_mean(
            preceding
        )

        if np.isnan(preceding_mean):
            preceding_mean = start_ndvi

        low_field_evidence = (
            preceding_mean
            <= LOW_NDVI
        )

        date = pd.Timestamp(
            dates[i]
        )

        season = classify_season(
            date
        )

        preferred = (
            season
            != "outside_preferred_window"
        )

        # ----------------------------------------------------------
        # Evidence score.
        # ----------------------------------------------------------

        score = 0.0

        score += min(
            growth,
            0.50,
        ) * 6.0

        score += (
            persistence * 3.0
        )

        if low_field_evidence:
            score += 1.5

        if preferred:
            score += 1.5

        if (
            growth >= STRONG_GROWTH
            and persistence >= 0.70
        ):
            score += 1.0

        # ----------------------------------------------------------
        # Confidence.
        # ----------------------------------------------------------

        if (
            score >= 5.5
            and growth >= 0.20
            and persistence >= 0.70
        ):

            confidence = "high"

        elif score >= 3.5:

            confidence = "medium"

        else:

            confidence = "low"

        candidates.append(
            {
                "index": i,

                "date": date,

                "date_lower":
                    date
                    - pd.Timedelta(
                        days=14
                    ),

                "date_upper":
                    date
                    + pd.Timedelta(
                        days=21
                    ),

                "start_ndvi":
                    float(start_ndvi),

                "peak_ndvi":
                    float(peak),

                "growth":
                    float(growth),

                "persistence":
                    float(persistence),

                "preceding_ndvi":
                    float(
                        preceding_mean
                    ),

                "low_field_evidence":
                    bool(
                        low_field_evidence
                    ),

                "season":
                    season,

                "preferred":
                    bool(preferred),

                "score":
                    float(score),

                "confidence":
                    confidence,
            }
        )

    return candidates


# ======================================================================
# CHOOSE BEST ONSET
# ======================================================================

def choose_best_onset(
    candidates,
    start_date=None,
    end_date=None,
):

    eligible = []

    for candidate in candidates:

        date = candidate["date"]

        if (
            start_date is not None
            and date < start_date
        ):
            continue

        if (
            end_date is not None
            and date > end_date
        ):
            continue

        eligible.append(
            candidate
        )

    if not eligible:
        return None

    # --------------------------------------------------------------
    # Prefer the earliest strong transition.
    #
    # This is deliberately NOT simply the highest NDVI point.
    # --------------------------------------------------------------

    high = [
        c
        for c in eligible
        if c["confidence"] == "high"
    ]

    if high:

        return min(
            high,
            key=lambda c: c["date"],
        )

    medium = [
        c
        for c in eligible
        if c["confidence"] == "medium"
    ]

    if medium:

        return min(
            medium,
            key=lambda c: c["date"],
        )

    return min(
        eligible,
        key=lambda c: c["date"],
    )


# ======================================================================
# CLASSIFY ONSET
# ======================================================================

def classify_onset(
    onset,
    previous_harvest,
):

    if previous_harvest is not None:

        gap = (
            onset["date"]
            - previous_harvest["date"]
        ).days

        # ----------------------------------------------------------
        # Strong ratoon/regrowth timing.
        # ----------------------------------------------------------

        if (
            MIN_POST_HARVEST_DAYS
            <= gap
            <= 120
        ):

            return {
                "type":
                    "ratoon_regrowth",

                "planting_status":
                    "not_actual_planting",

                "ratoon_flag":
                    True,

                "confidence":
                    "high"
                    if onset[
                        "confidence"
                    ] == "high"
                    else "medium",
            }

    # --------------------------------------------------------------
    # Probable new planting.
    # --------------------------------------------------------------

    if (
        onset[
            "low_field_evidence"
        ]
        and
        onset[
            "preferred"
        ]
        and
        onset[
            "confidence"
        ] == "high"
    ):

        return {
            "type":
                "new_planting",

            "planting_status":
                "probable_new_planting",

            "ratoon_flag":
                False,

            "confidence":
                "high",
        }

    # --------------------------------------------------------------
    # Strong establishment but season uncertain.
    # --------------------------------------------------------------

    if (
        onset[
            "low_field_evidence"
        ]
        and
        onset[
            "growth"
        ] >= STRONG_GROWTH
        and
        onset[
            "persistence"
        ] >= 0.70
    ):

        return {
            "type":
                "uncertain_cycle_onset",

            "planting_status":
                "possible_new_planting",

            "ratoon_flag":
                False,

            "confidence":
                "medium",
        }

    return {
        "type":
            "uncertain_cycle_onset",

        "planting_status":
            "not_confirmed_as_planting",

        "ratoon_flag":
            False,

        "confidence":
            "low"
            if onset[
                "confidence"
            ] == "low"
            else "medium",
    }


# ======================================================================
# SEQUENTIAL RECONSTRUCTION
# ======================================================================

def reconstruct_plot(
    plot_id,
    df,
):

    df = prepare_series(df)

    if df.empty:

        return [
            make_empty_record(
                plot_id,
                "insufficient_evidence",
                "empty_time_series",
            )
        ]

    valid = df[
        "ndvi_smooth"
    ].notna().sum()

    if valid < 12:

        return [
            make_empty_record(
                plot_id,
                "insufficient_evidence",
                "too_few_valid_ndvi_observations",
            )
        ]

    # --------------------------------------------------------------
    # Detect all possible transitions once.
    # --------------------------------------------------------------

    candidates = detect_onset_candidates(
        df
    )

    harvests = detect_harvests(
        df
    )

    # --------------------------------------------------------------
    # Pre-existing crop detection.
    # --------------------------------------------------------------

    first_values = (
        df[
            "ndvi_smooth"
        ]
        .dropna()
        .head(4)
    )

    first_mean = safe_mean(
        first_values
    )

    pre_existing = (
        not np.isnan(first_mean)
        and first_mean >= ESTABLISHED_NDVI
    )

    # --------------------------------------------------------------
    # SEQUENTIAL STATE MACHINE
    # --------------------------------------------------------------

    cycles = []

    search_start = (
        df["week_start"].min()
    )

    previous_harvest = None

    used_onset_dates = set()

    harvest_index = 0

    while harvest_index < len(harvests):

        harvest = harvests[
            harvest_index
        ]

        # ----------------------------------------------------------
        # Ignore harvests before the current search window.
        # ----------------------------------------------------------

        if (
            previous_harvest is not None
            and
            harvest["date"]
            <= previous_harvest["date"]
        ):

            harvest_index += 1
            continue

        # ----------------------------------------------------------
        # Find onset BEFORE this harvest.
        # ----------------------------------------------------------

        onset = choose_best_onset(
            candidates,
            start_date=search_start,
            end_date=(
                harvest["date"]
                - pd.Timedelta(
                    days=MIN_CYCLE_DAYS
                )
            ),
        )

        # ----------------------------------------------------------
        # If no onset is found, look for a nearer onset.
        #
        # This allows ratoon cycles and shorter transitions to be
        # represented without creating overlap.
        # ----------------------------------------------------------

        if onset is None:

            onset = choose_best_onset(
                candidates,
                start_date=search_start,
                end_date=(
                    harvest["date"]
                    - pd.Timedelta(
                        days=30
                    )
                ),
            )

        if onset is None:

            harvest_index += 1
            continue

        # ----------------------------------------------------------
        # Prevent duplicate onset reuse.
        # ----------------------------------------------------------

        if (
            onset["date"]
            in used_onset_dates
        ):

            search_start = (
                onset["date"]
                + pd.Timedelta(
                    days=7
                )
            )

            harvest_index += 1
            continue

        # ----------------------------------------------------------
        # Verify chronology.
        # ----------------------------------------------------------

        if (
            onset["date"]
            >= harvest["date"]
        ):

            harvest_index += 1
            continue

        duration = (
            harvest["date"]
            - onset["date"]
        ).days

        # ----------------------------------------------------------
        # Reject impossible duration.
        # ----------------------------------------------------------

        if duration > MAX_CYCLE_DAYS:

            # We retain the onset as a possible open cycle later,
            # but do not create a falsely long completed cycle.
            harvest_index += 1
            continue

        # ----------------------------------------------------------
        # Classify.
        # ----------------------------------------------------------

        classification = classify_onset(
            onset,
            previous_harvest,
        )

        confidence = combine_confidence(
            onset[
                "confidence"
            ],
            classification[
                "confidence"
            ],
        )

        # ----------------------------------------------------------
        # Build cycle.
        # ----------------------------------------------------------

        row = build_cycle_row(
            plot_id,
            len(cycles) + 1,
            onset,
            harvest,
            classification,
            confidence,
            pre_existing,
            open_cycle=False,
        )

        cycles.append(
            row
        )

        used_onset_dates.add(
            onset["date"]
        )

        previous_harvest = harvest

        # ----------------------------------------------------------
        # CRITICAL:
        #
        # Next cycle search begins AFTER THIS HARVEST.
        # This is what prevents overlapping cycles.
        # ----------------------------------------------------------

        search_start = (
            harvest["date"]
            + pd.Timedelta(
                days=MIN_POST_HARVEST_DAYS
            )
        )

        harvest_index += 1

    # ==================================================================
    # OPEN FINAL CYCLE
    # ==================================================================

    final_candidate = choose_best_onset(
        candidates,
        start_date=search_start,
        end_date=None,
    )

    if final_candidate is not None:

        if (
            final_candidate["date"]
            not in used_onset_dates
        ):

            classification = classify_onset(
                final_candidate,
                previous_harvest,
            )

            confidence = combine_confidence(
                final_candidate[
                    "confidence"
                ],
                classification[
                    "confidence"
                ],
            )

            row = build_cycle_row(
                plot_id,
                len(cycles) + 1,
                final_candidate,
                None,
                classification,
                confidence,
                pre_existing,
                open_cycle=True,
            )

            cycles.append(
                row
            )

    # ==================================================================
    # NO CYCLES
    # ==================================================================

    if not cycles:

        if pre_existing:

            return [
                make_empty_record(
                    plot_id,
                    "pre_existing_or_continuous_crop",
                    "high_ndvi_at_observation_boundary",
                )
            ]

        return [
            make_empty_record(
                plot_id,
                "insufficient_evidence",
                "no_reliable_cycle_transition",
            )
        ]

    return cycles


# ======================================================================
# BUILD OUTPUT ROW
# ======================================================================

def build_cycle_row(
    plot_id,
    number,
    onset,
    harvest,
    classification,
    confidence,
    pre_existing,
    open_cycle,
):

    onset_date = onset[
        "date"
    ]

    if harvest is not None:

        harvest_date = harvest[
            "date"
        ]

        duration = (
            harvest_date
            - onset_date
        ).days

        duration_months = (
            duration
            / 30.4375
        )

    else:

        harvest_date = pd.NaT
        duration = np.nan
        duration_months = np.nan

    new_planting = (
        classification[
            "type"
        ]
        == "new_planting"
    )

    return {
        "plot_id":
            plot_id,

        "cycle_number":
            number,

        "plot_status":
            "open_cycle"
            if open_cycle
            else "cycle_detected",

        "cycle_onset_date":
            onset_date,

        "cycle_onset_lower":
            onset[
                "date_lower"
            ],

        "cycle_onset_upper":
            onset[
                "date_upper"
            ],

        "harvest_date_estimated":
            harvest_date,

        "cycle_duration_days":
            duration,

        "cycle_duration_months":
            (
                round(
                    duration_months,
                    1,
                )
                if np.isfinite(
                    duration_months
                )
                else np.nan
            ),

        "cycle_onset_type":
            classification[
                "type"
            ],

        "planting_status":
            classification[
                "planting_status"
            ],

        "planting_date_estimated":
            (
                onset_date
                if new_planting
                else pd.NaT
            ),

        "planting_date_lower":
            (
                onset[
                    "date_lower"
                ]
                if new_planting
                else pd.NaT
            ),

        "planting_date_upper":
            (
                onset[
                    "date_upper"
                ]
                if new_planting
                else pd.NaT
            ),

        "ratoon_flag":
            classification[
                "ratoon_flag"
            ],

        "long_cycle_flag":
            (
                duration > 600
                if np.isfinite(
                    duration
                )
                else False
            ),

        "planting_date_source":
            (
                "satellite_phenology_inference"
                if new_planting
                else
                "not_actual_planting"
                if classification[
                    "type"
                ]
                == "ratoon_regrowth"
                else
                "satellite_cycle_onset_inference"
            ),

        "confidence":
            confidence,

        "establishment_score":
            round(
                onset[
                    "score"
                ],
                3,
            ),

        "establishment_ndvi":
            round(
                onset[
                    "start_ndvi"
                ],
                4,
            ),

        "peak_ndvi_after_onset":
            round(
                onset[
                    "peak_ndvi"
                ],
                4,
            ),

        "growth_signal":
            round(
                onset[
                    "growth"
                ],
                4,
            ),

        "growth_persistence":
            round(
                onset[
                    "persistence"
                ],
                3,
            ),

        "preceding_ndvi":
            round(
                onset[
                    "preceding_ndvi"
                ],
                4,
            ),

        "low_field_evidence":
            onset[
                "low_field_evidence"
            ],

        "preferred_planting_window":
            onset[
                "preferred"
            ],

        "season":
            onset[
                "season"
            ],

        "regional_expected_cycle_months":
            expected_cycle_months(
                onset[
                    "season"
                ]
            ),

        "harvest_before_ndvi":
            (
                harvest[
                    "before_ndvi"
                ]
                if harvest
                else np.nan
            ),

        "harvest_after_ndvi":
            (
                harvest[
                    "after_ndvi"
                ]
                if harvest
                else np.nan
            ),

        "harvest_ndvi_drop":
            (
                harvest[
                    "drop"
                ]
                if harvest
                else np.nan
            ),

        "pre_existing_at_observation_start":
            pre_existing,

        "open_cycle":
            open_cycle,
    }


# ======================================================================
# EMPTY / STATUS RECORD
# ======================================================================

def make_empty_record(
    plot_id,
    status,
    reason,
):

    return {
        "plot_id":
            plot_id,

        "cycle_number":
            1,

        "plot_status":
            status,

        "status_reason":
            reason,

        "cycle_onset_date":
            pd.NaT,

        "cycle_onset_lower":
            pd.NaT,

        "cycle_onset_upper":
            pd.NaT,

        "harvest_date_estimated":
            pd.NaT,

        "cycle_duration_days":
            np.nan,

        "cycle_duration_months":
            np.nan,

        "cycle_onset_type":
            "no_cycle",

        "planting_status":
            "not_inferred",

        "planting_date_estimated":
            pd.NaT,

        "planting_date_lower":
            pd.NaT,

        "planting_date_upper":
            pd.NaT,

        "ratoon_flag":
            False,

        "long_cycle_flag":
            False,

        "planting_date_source":
            "not_inferred",

        "confidence":
            "none",
    }


# ======================================================================
# VALIDATION
# ======================================================================

def validate_output(result):

    errors = []

    for plot_id, group in result.groupby(
        "plot_id"
    ):

        cycles = group[
            group[
                "cycle_onset_date"
            ].notna()
        ].copy()

        cycles = cycles.sort_values(
            "cycle_onset_date"
        )

        previous_harvest = None

        for _, row in cycles.iterrows():

            onset = row[
                "cycle_onset_date"
            ]

            harvest = row[
                "harvest_date_estimated"
            ]

            # ------------------------------------------------------
            # Harvest must be after onset.
            # ------------------------------------------------------

            if (
                pd.notna(harvest)
                and
                harvest <= onset
            ):

                errors.append(
                    (
                        plot_id,
                        "harvest_before_onset",
                        onset,
                        harvest,
                    )
                )

            # ------------------------------------------------------
            # A new onset must be AFTER previous harvest.
            # ------------------------------------------------------

            if (
                previous_harvest
                is not None
                and
                onset <= previous_harvest
            ):

                errors.append(
                    (
                        plot_id,
                        "cycle_overlap",
                        onset,
                        previous_harvest,
                    )
                )

            if pd.notna(harvest):

                previous_harvest = harvest

    # --------------------------------------------------------------
    # Duplicate onset dates.
    # --------------------------------------------------------------

    duplicates = result[
        result[
            "cycle_onset_date"
        ].notna()
    ].duplicated(
        subset=[
            "plot_id",
            "cycle_onset_date",
        ],
        keep=False,
    )

    duplicate_count = int(
        duplicates.sum()
    )

    return errors, duplicate_count


# ======================================================================
# MAIN
# ======================================================================

def main():

    print("=" * 76)
    print(
        "KIAAR — STEP 05b"
    )
    print(
        "Sequential Crop-Cycle Reconstruction"
    )
    print("=" * 76)

    if not os.path.exists(
        INPUT_PATH
    ):

        raise FileNotFoundError(
            f"\nInput file not found:\n"
            f"{INPUT_PATH}"
        )

    print(
        f"\nLoading:\n{INPUT_PATH}"
    )

    df = pd.read_csv(
        INPUT_PATH,
        low_memory=False,
    )

    required = [
        "plot_id",
        "week_start",
        "ndvi_mean",
    ]

    missing = [
        c
        for c in required
        if c not in df.columns
    ]

    if missing:

        raise RuntimeError(
            "Missing required columns: "
            + ", ".join(
                missing
            )
        )

    df[
        "plot_id"
    ] = df[
        "plot_id"
    ].astype(str)

    plots = sorted(
        df[
            "plot_id"
        ].unique()
    )

    print(
        f"Found {len(plots)} plots."
    )

    results = []

    for number, plot_id in enumerate(
        plots,
        start=1,
    ):

        plot_df = df[
            df[
                "plot_id"
            ]
            == plot_id
        ].copy()

        rows = reconstruct_plot(
            plot_id,
            plot_df,
        )

        results.extend(
            rows
        )

        print(
            f"[{number}/{len(plots)}] "
            f"{plot_id} → "
            f"{len(rows)} record(s)"
        )

    result = pd.DataFrame(
        results
    )

    if result.empty:

        raise RuntimeError(
            "No output records generated."
        )

    # --------------------------------------------------------------
    # Make sure all plots survived.
    # --------------------------------------------------------------

    represented = set(
        result[
            "plot_id"
        ]
    )

    missing_plots = (
        set(plots)
        - represented
    )

    if missing_plots:

        raise RuntimeError(
            "Plots missing from output:\n"
            + "\n".join(
                sorted(
                    missing_plots
                )
            )
        )

    # --------------------------------------------------------------
    # Date columns.
    # --------------------------------------------------------------

    date_columns = [
        "cycle_onset_date",
        "cycle_onset_lower",
        "cycle_onset_upper",
        "harvest_date_estimated",
        "planting_date_estimated",
        "planting_date_lower",
        "planting_date_upper",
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
    # Re-number cycles after sorting.
    # --------------------------------------------------------------

    result[
        "cycle_number"
    ] = (
        result
        .groupby("plot_id")
        .cumcount()
        + 1
    )

    # --------------------------------------------------------------
    # Validate.
    # --------------------------------------------------------------

    print()
    print("=" * 76)
    print("VALIDATION")
    print("=" * 76)

    errors, duplicates = (
        validate_output(
            result
        )
    )

    if duplicates > 0:

        print(
            f"ERROR: {duplicates} "
            "duplicate onset records."
        )

        raise RuntimeError(
            "Duplicate cycle onsets detected."
        )

    if errors:

        print(
            f"ERROR: {len(errors)} "
            "temporal consistency problems."
        )

        for error in errors[:30]:

            print(error)

        raise RuntimeError(
            "Sequential cycle validation failed."
        )

    print(
        "✓ No overlapping cycles."
    )

    print(
        "✓ No duplicate cycle onset dates."
    )

    print(
        f"✓ All {len(plots)} plots represented."
    )

    # --------------------------------------------------------------
    # Validate completed cycle durations.
    # --------------------------------------------------------------

    completed = result[
        result[
            "harvest_date_estimated"
        ].notna()
        &
        result[
            "cycle_onset_date"
        ].notna()
    ].copy()

    if not completed.empty:

        too_short = (
            completed[
                "cycle_duration_days"
            ]
            < MIN_CYCLE_DAYS
        )

        too_long = (
            completed[
                "cycle_duration_days"
            ]
            > MAX_CYCLE_DAYS
        )

        print(
            f"Completed cycles: "
            f"{len(completed)}"
        )

        print(
            f"Cycles shorter than "
            f"{MIN_CYCLE_DAYS} days: "
            f"{int(too_short.sum())}"
        )

        print(
            f"Cycles longer than "
            f"{MAX_CYCLE_DAYS} days: "
            f"{int(too_long.sum())}"
        )

    # --------------------------------------------------------------
    # Save.
    # --------------------------------------------------------------

    result.to_csv(
        OUTPUT_PATH,
        index=False,
        date_format="%Y-%m-%d",
    )

    # ==================================================================
    # SUMMARY
    # ==================================================================

    print()
    print("=" * 76)
    print("KIAAR — STEP 05b SUMMARY")
    print("=" * 76)

    print(
        f"\nOutput records: "
        f"{len(result)}"
    )

    print(
        f"Plots represented: "
        f"{result['plot_id'].nunique()}"
        f"/{len(plots)}"
    )

    print(
        "\nPlot status:"
    )

    print(
        result[
            "plot_status"
        ]
        .value_counts(
            dropna=False
        )
    )

    print(
        "\nCycle onset type:"
    )

    print(
        result[
            "cycle_onset_type"
        ]
        .value_counts(
            dropna=False
        )
    )

    print(
        "\nPlanting status:"
    )

    print(
        result[
            "planting_status"
        ]
        .value_counts(
            dropna=False
        )
    )

    print(
        "\nConfidence:"
    )

    print(
        result[
            "confidence"
        ]
        .value_counts(
            dropna=False
        )
    )

    print(
        "\nRatoon cycles:"
    )

    print(
        int(
            result[
                "ratoon_flag"
            ].sum()
        )
    )

    print(
        "\nProbable new plantings:"
    )

    print(
        int(
            (
                result[
                    "cycle_onset_type"
                ]
                == "new_planting"
            ).sum()
        )
    )

    print(
        "\nUncertain cycle onsets:"
    )

    print(
        int(
            (
                result[
                    "cycle_onset_type"
                ]
                == "uncertain_cycle_onset"
            ).sum()
        )
    )

    print(
        "\nOpen cycles:"
    )

    print(
        int(
            result[
                "open_cycle"
            ].sum()
        )
    )

    print(
        "\nLong completed cycles:"
    )

    print(
        int(
            result[
                "long_cycle_flag"
            ].sum()
        )
    )

    print(
        "\nPre-existing crop plots:"
    )

    if (
        "pre_existing_at_observation_start"
        in result.columns
    ):

        print(
            result[
                result[
                    "pre_existing_at_observation_start"
                ]
                == True
            ][
                "plot_id"
            ].nunique()
        )

    print(
        "\nFirst 30 records:"
    )

    print(
        result.head(30).to_string(
            index=False
        )
    )

    print()
    print("=" * 76)

    print(
        f"Written to:\n"
        f"{OUTPUT_PATH}"
    )

    print()
    print(
        "IMPORTANT:"
    )

    print(
        "Do NOT run Step 06 yet."
    )

    print(
        "Step 06 must use cycle_onset_date "
        "and distinguish new planting from ratoon regrowth."
    )


if __name__ == "__main__":
    main()