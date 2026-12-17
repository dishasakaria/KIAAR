"""
======================================================================
KIAAR — STEP 06 v3
Bounded cycle-aware Growing Degree Days
======================================================================

Uses:
    data/processed/master_daily.csv
    data/processed/crop_cycles_gdd_ready.csv

Main correction from 06 v2:
---------------------------
OPEN cycles without a detected harvest are NOT allowed to accumulate
GDD indefinitely until the end of the dataset.

For a completed cycle:

    cycle onset -> detected harvest

For an open/incomplete cycle:

    cycle onset -> cycle onset + MAX_CYCLE_DAYS

After the defensible maximum duration, observations are marked:

    unassigned_after_cycle_limit

They are NOT discarded from master_daily.csv.

This prevents multi-year NDVI inference gaps from being interpreted as
one continuous physiological crop cycle.

======================================================================
"""

import os
import numpy as np
import pandas as pd


# ======================================================================
# PATHS
# ======================================================================

MASTER_PATH = (
    "data/processed/"
    "master_daily.csv"
)

CYCLES_PATH = (
    "data/processed/"
    "crop_cycles_gdd_ready.csv"
)


# ======================================================================
# MODEL PARAMETERS
# ======================================================================

TBASE_C = 10.0

# Maximum defensible continuous physiological cycle.
MAX_CYCLE_DAYS = 720

# Short grace period around a detected onset.
ONSET_DATE_TOLERANCE_DAYS = 0


# ======================================================================
# REQUIRED COLUMNS
# ======================================================================

MASTER_REQUIRED = [
    "plot_id",
    "date",
    "T2M_MAX",
    "T2M_MIN",
]

CYCLE_REQUIRED = [
    "plot_id",
    "cycle_number",
    "cycle_onset_date",
    "cycle_onset_type",
    "qc_status",
    "cycle_use_for_gdd",
]


# ======================================================================
# LOAD MASTER
# ======================================================================

def load_master():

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
        for c in MASTER_REQUIRED
        if c not in df.columns
    ]

    if missing:

        raise RuntimeError(
            "master_daily.csv is missing:\n"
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

    df["T2M_MAX"] = pd.to_numeric(
        df["T2M_MAX"],
        errors="coerce",
    )

    df["T2M_MIN"] = pd.to_numeric(
        df["T2M_MIN"],
        errors="coerce",
    )

    return df


# ======================================================================
# LOAD CYCLES
# ======================================================================

def load_cycles():

    print(
        "Loading crop_cycles_gdd_ready.csv..."
    )

    cycles = pd.read_csv(
        CYCLES_PATH,
        low_memory=False,
    )

    missing = [
        c
        for c in CYCLE_REQUIRED
        if c not in cycles.columns
    ]

    if missing:

        raise RuntimeError(
            "crop_cycles_gdd_ready.csv is missing:\n"
            + "\n".join(missing)
        )

    cycles["plot_id"] = (
        cycles["plot_id"]
        .astype(str)
    )

    cycles[
        "cycle_onset_date"
    ] = pd.to_datetime(
        cycles[
            "cycle_onset_date"
        ],
        errors="coerce",
    )

    if "harvest_date_estimated" in cycles.columns:

        cycles[
            "harvest_date_estimated"
        ] = pd.to_datetime(
            cycles[
                "harvest_date_estimated"
            ],
            errors="coerce",
        )

    cycles[
        "cycle_use_for_gdd"
    ] = cycles[
        "cycle_use_for_gdd"
    ].fillna(False).astype(bool)

    # Only rows with an actual onset can drive GDD.
    cycles = cycles[
        cycles[
            "cycle_use_for_gdd"
        ]
        &
        cycles[
            "cycle_onset_date"
        ].notna()
    ].copy()

    cycles = cycles.sort_values(
        [
            "plot_id",
            "cycle_onset_date",
        ]
    ).reset_index(
        drop=True
    )

    return cycles


# ======================================================================
# VALIDATE CYCLE TABLE
# ======================================================================

def validate_cycles(
    cycles
):

    problems = []

    for plot_id, group in cycles.groupby(
        "plot_id"
    ):

        group = group.sort_values(
            "cycle_onset_date"
        )

        previous_harvest = None
        previous_onset = None

        for _, row in group.iterrows():

            onset = row[
                "cycle_onset_date"
            ]

            harvest = row.get(
                "harvest_date_estimated",
                pd.NaT,
            )

            if (
                previous_onset
                is not None
                and onset <= previous_onset
            ):

                problems.append(
                    (
                        plot_id,
                        "duplicate_or_nonchronological_onset",
                        onset,
                        previous_onset,
                    )
                )

            if (
                previous_harvest
                is not None
                and onset <= previous_harvest
            ):

                problems.append(
                    (
                        plot_id,
                        "cycle_overlap",
                        onset,
                        previous_harvest,
                    )
                )

            if (
                pd.notna(harvest)
                and harvest <= onset
            ):

                problems.append(
                    (
                        plot_id,
                        "harvest_before_onset",
                        onset,
                        harvest,
                    )
                )

            # A completed cycle must not exceed the hard bound.
            if pd.notna(harvest):

                duration = (
                    harvest - onset
                ).days

                if duration > MAX_CYCLE_DAYS:

                    problems.append(
                        (
                            plot_id,
                            "completed_cycle_exceeds_max_duration",
                            duration,
                        )
                    )

            previous_onset = onset

            if pd.notna(harvest):

                previous_harvest = harvest

    if problems:

        print(
            f"ERROR: {len(problems)} cycle problems."
        )

        for problem in problems[:30]:
            print(problem)

        raise RuntimeError(
            "Cycle table failed validation."
        )

    print(
        "✓ Cycle chronology valid."
    )

    print(
        f"✓ Usable cycles: {len(cycles)}"
    )

    print(
        f"✓ Plots represented: "
        f"{cycles['plot_id'].nunique()}"
    )


# ======================================================================
# DETERMINE EFFECTIVE CYCLE END
# ======================================================================

def effective_cycle_end(
    onset,
    harvest,
    next_onset,
):

    # --------------------------------------------------------------
    # If harvest exists, it is the primary biological endpoint.
    # --------------------------------------------------------------

    if pd.notna(harvest):

        end = harvest

        if pd.notna(next_onset):

            end = min(
                end,
                next_onset
                - pd.Timedelta(days=1)
            )

        return end, "detected_harvest"

    # --------------------------------------------------------------
    # No harvest detected:
    #
    # Bound the physiological clock.
    # --------------------------------------------------------------

    bounded_end = (
        onset
        + pd.Timedelta(
            days=MAX_CYCLE_DAYS
        )
    )

    if pd.notna(next_onset):

        bounded_end = min(
            bounded_end,
            next_onset
            - pd.Timedelta(days=1)
        )

    return (
        bounded_end,
        "maximum_cycle_duration"
    )


# ======================================================================
# ASSIGN DAILY OBSERVATIONS
# ======================================================================

def assign_cycles(
    master,
    cycles,
):

    print()
    print(
        "Assigning daily observations "
        "to bounded physiological cycles..."
    )

    output_columns = {
        "cycle_id":
            pd.NA,

        "cycle_number":
            pd.NA,

        "cycle_onset_date":
            pd.NaT,

        "cycle_effective_end_date":
            pd.NaT,

        "cycle_type":
            pd.NA,

        "cycle_qc_status":
            pd.NA,

        "cycle_use_for_gdd":
            False,

        "harvest_date_estimated":
            pd.NaT,

        "gdd_assignment_status":
            "no_cycle_assigned",

        "gdd_start_source":
            pd.NA,

        "gdd_cycle_end_source":
            pd.NA,
    }

    for column, default in output_columns.items():
        master[column] = default

    assigned_total = 0
    limited_total = 0
    harvest_end_total = 0

    for plot_id, plot_cycles in cycles.groupby(
        "plot_id"
    ):

        plot_cycles = plot_cycles.sort_values(
            "cycle_onset_date"
        ).reset_index(
            drop=True
        )

        for i, cycle in plot_cycles.iterrows():

            onset = cycle[
                "cycle_onset_date"
            ]

            harvest = cycle.get(
                "harvest_date_estimated",
                pd.NaT,
            )

            # Next physiological onset.
            if i + 1 < len(
                plot_cycles
            ):

                next_onset = plot_cycles.iloc[
                    i + 1
                ][
                    "cycle_onset_date"
                ]

            else:

                next_onset = pd.NaT

            effective_end, end_source = (
                effective_cycle_end(
                    onset,
                    harvest,
                    next_onset,
                )
            )

            cycle_number = int(
                cycle[
                    "cycle_number"
                ]
            )

            cycle_id = (
                f"{plot_id}"
                f"_C{cycle_number:02d}"
            )

            mask = (
                (
                    master[
                        "plot_id"
                    ]
                    == plot_id
                )
                &
                (
                    master[
                        "date"
                    ] >= onset
                )
                &
                (
                    master[
                        "date"
                    ] <= effective_end
                )
            )

            indices = master.index[
                mask
            ]

            if len(indices) == 0:

                continue

            master.loc[
                indices,
                "cycle_id"
            ] = cycle_id

            master.loc[
                indices,
                "cycle_number"
            ] = cycle_number

            master.loc[
                indices,
                "cycle_onset_date"
            ] = onset

            master.loc[
                indices,
                "cycle_effective_end_date"
            ] = effective_end

            master.loc[
                indices,
                "cycle_type"
            ] = cycle[
                "cycle_onset_type"
            ]

            master.loc[
                indices,
                "cycle_qc_status"
            ] = cycle[
                "qc_status"
            ]

            master.loc[
                indices,
                "cycle_use_for_gdd"
            ] = True

            if pd.notna(harvest):

                master.loc[
                    indices,
                    "harvest_date_estimated"
                ] = harvest

            master.loc[
                indices,
                "gdd_assignment_status"
            ] = (
                "assigned_to_cycle"
            )

            master.loc[
                indices,
                "gdd_start_source"
            ] = (
                cycle[
                    "cycle_onset_type"
                ]
            )

            master.loc[
                indices,
                "gdd_cycle_end_source"
            ] = end_source

            assigned_total += len(
                indices
            )

            if end_source == "detected_harvest":

                harvest_end_total += len(
                    indices
                )

            else:

                limited_total += len(
                    indices
                )

    # --------------------------------------------------------------
    # Explicitly identify data after an open-cycle limit.
    #
    # These records are NOT deleted; they are simply not assigned
    # to a physiological cycle.
    # --------------------------------------------------------------

    for plot_id, plot_cycles in cycles.groupby(
        "plot_id"
    ):

        plot_cycles = plot_cycles.sort_values(
            "cycle_onset_date"
        )

        for _, cycle in plot_cycles.iterrows():

            onset = cycle[
                "cycle_onset_date"
            ]

            harvest = cycle.get(
                "harvest_date_estimated",
                pd.NaT,
            )

            if pd.notna(harvest):
                continue

            end = (
                onset
                + pd.Timedelta(
                    days=MAX_CYCLE_DAYS
                )
            )

            mask = (
                (
                    master[
                        "plot_id"
                    ]
                    == plot_id
                )
                &
                (
                    master[
                        "date"
                    ] > end
                )
                &
                (
                    master[
                        "date"
                    ]
                    < (
                        master[
                            "date"
                        ].max()
                        + pd.Timedelta(
                            days=1
                        )
                    )
                )
                &
                master[
                    "cycle_id"
                ].isna()
            )

            indices = master.index[
                mask
            ]

            if len(indices):

                # Only mark rows after this cycle limit
                # if they occur before another known cycle.
                if (
                    plot_cycles[
                        "cycle_onset_date"
                    ]
                    > end
                ).any():

                    next_onset = (
                        plot_cycles[
                            plot_cycles[
                                "cycle_onset_date"
                            ]
                            > end
                        ][
                            "cycle_onset_date"
                        ].min()
                    )

                    indices = master.index[
                        mask
                        &
                        (
                            master[
                                "date"
                            ]
                            <
                            next_onset
                        )
                    ]

                master.loc[
                    indices,
                    "gdd_assignment_status"
                ] = (
                    "unassigned_after_cycle_limit"
                )

    print(
        f"Assigned daily rows: "
        f"{assigned_total:,}"
    )

    print(
        f"Rows ending at detected harvest: "
        f"{harvest_end_total:,}"
    )

    print(
        f"Rows ending at maximum cycle duration: "
        f"{limited_total:,}"
    )

    return master


# ======================================================================
# COMPUTE DAILY GDD
# ======================================================================

def compute_daily_gdd(
    master
):

    print()
    print(
        "Computing daily GDD..."
    )

    master[
        "gdd_daily"
    ] = (
        (
            master[
                "T2M_MAX"
            ]
            +
            master[
                "T2M_MIN"
            ]
        )
        / 2.0
        - TBASE_C
    ).clip(
        lower=0
    )

    missing_temp = (
        master[
            "T2M_MAX"
        ].isna()
        |
        master[
            "T2M_MIN"
        ].isna()
    )

    master.loc[
        missing_temp,
        "gdd_daily"
    ] = np.nan

    return master


# ======================================================================
# CYCLE-LEVEL ACCUMULATION
# ======================================================================

def compute_cycle_gdd(
    master
):

    print()
    print(
        "Computing cycle-aware cumulative GDD..."
    )

    master[
        "gdd_accumulated"
    ] = np.nan

    master[
        "days_since_cycle_onset"
    ] = np.nan

    assigned = (
        master[
            "cycle_id"
        ].notna()
    )

    if not assigned.any():

        return master

    working = master.loc[
        assigned
    ].copy()

    working = working.sort_values(
        [
            "plot_id",
            "cycle_id",
            "date",
        ]
    )

    # Cumulative GDD within the bounded cycle only.
    working[
        "gdd_accumulated"
    ] = (
        working
        .groupby(
            "cycle_id"
        )[
            "gdd_daily"
        ]
        .cumsum()
    )

    working[
        "days_since_cycle_onset"
    ] = (
        working[
            "date"
        ]
        -
        working[
            "cycle_onset_date"
        ]
    ).dt.days

    master.loc[
        working.index,
        "gdd_accumulated"
    ] = working[
        "gdd_accumulated"
    ]

    master.loc[
        working.index,
        "days_since_cycle_onset"
    ] = working[
        "days_since_cycle_onset"
    ]

    master[
        "physiological_gdd_available"
    ] = (
        master[
            "gdd_accumulated"
        ].notna()
    )

    return master


# ======================================================================
# CALENDAR YEAR COMPARISON
# ======================================================================

def compute_calendar_reference(
    master
):

    print()
    print(
        "Computing calendar-year reference GDD..."
    )

    master[
        "calendar_year"
    ] = master[
        "date"
    ].dt.year

    master[
        "calendar_year_gdd_daily"
    ] = master[
        "gdd_daily"
    ]

    master[
        "calendar_year_gdd_accumulated"
    ] = (
        master
        .sort_values(
            [
                "plot_id",
                "date",
            ]
        )
        .groupby(
            [
                "plot_id",
                "calendar_year",
            ]
        )[
            "calendar_year_gdd_daily"
        ]
        .cumsum()
    )

    master[
        "days_since_year_start"
    ] = (
        master[
            "date"
        ]
        -
        pd.to_datetime(
            master[
                "calendar_year"
            ].astype(str)
            + "-01-01"
        )
    ).dt.days

    return master


# ======================================================================
# CYCLE SANITY CHECK
# ======================================================================

def validate_cycle_gdd(
    master
):

    print()
    print("=" * 76)
    print(
        "CYCLE GDD SANITY CHECK"
    )
    print("=" * 76)

    observed_max_daily = (
        master[
            "gdd_daily"
        ].max()
    )

    theoretical_daily = (
        observed_max_daily
    )

    print(
        f"Observed maximum daily GDD: "
        f"{observed_max_daily:.2f}"
    )

    summary = (
        master[
            master[
                "cycle_id"
            ].notna()
        ]
        .groupby(
            [
                "plot_id",
                "cycle_id",
            ]
        )
        .agg(
            start=(
                "date",
                "min",
            ),

            end=(
                "date",
                "max",
            ),

            rows=(
                "date",
                "size",
            ),

            gdd=(
                "gdd_accumulated",
                "max",
            ),

            cycle_type=(
                "cycle_type",
                "first",
            ),

            end_source=(
                "gdd_cycle_end_source",
                "first",
            ),
        )
        .reset_index()
    )

    if summary.empty:

        raise RuntimeError(
            "No cycle GDD records exist."
        )

    summary[
        "days_assigned"
    ] = (
        summary["end"]
        - summary["start"]
    ).dt.days + 1

    # --------------------------------------------------------------
    # The absolute maximum possible GDD for each assigned interval
    # is:
    #
    # days × observed maximum daily GDD
    # --------------------------------------------------------------

    summary[
        "theoretical_gdd_upper_bound"
    ] = (
        summary[
            "days_assigned"
        ]
        * theoretical_daily
    )

    summary[
        "gdd_bound_violation"
    ] = (
        summary[
            "gdd"
        ]
        >
        summary[
            "theoretical_gdd_upper_bound"
        ]
        + 1e-6
    )

    violations = summary[
        summary[
            "gdd_bound_violation"
        ]
    ]

    print()
    print(
        f"Cycle records: "
        f"{len(summary)}"
    )

    print(
        f"GDD bound violations: "
        f"{len(violations)}"
    )

    if len(violations):

        print(
            violations
            .sort_values(
                "gdd",
                ascending=False,
            )
            .head(20)
            .to_string(
                index=False
            )
        )

        raise RuntimeError(
            "Physiological GDD exceeds the mathematical "
            "bound of its assigned date interval."
        )

    print(
        "✓ Every cycle obeys the mathematical GDD bound."
    )

    print()
    print(
        "-- Physiological GDD summary --"
    )

    print(
        summary[
            "gdd"
        ]
        .describe()
        .round(1)
    )

    print()
    print(
        "-- Top 20 cycles by physiological GDD --"
    )

    print(
        summary
        .sort_values(
            "gdd",
            ascending=False,
        )
        .head(20)
        .to_string(
            index=False
        )
    )

    return summary


# ======================================================================
# FINAL SANITY CHECK
# ======================================================================

def final_sanity(
    master,
    cycles,
):

    print()
    print("=" * 76)
    print(
        "FINAL VALIDATION"
    )
    print("=" * 76)

    assigned = (
        master[
            "cycle_id"
        ].notna()
    )

    print(
        f"Master rows: "
        f"{len(master):,}"
    )

    print(
        f"Assigned rows: "
        f"{int(assigned.sum()):,}"
    )

    print(
        f"Unassigned rows: "
        f"{int((~assigned).sum()):,}"
    )

    print(
        f"Assignment coverage: "
        f"{assigned.mean() * 100:.2f}%"
    )

    print()
    print(
        "-- Assignment status --"
    )

    print(
        master[
            "gdd_assignment_status"
        ]
        .value_counts(
            dropna=False
        )
    )

    print()
    print(
        "-- Cycle types --"
    )

    print(
        cycles[
            "cycle_onset_type"
        ]
        .value_counts(
            dropna=False
        )
    )

    print()
    print(
        "-- Physiological GDD by cycle type --"
    )

    grouped = (
        master[
            master[
                "cycle_id"
            ].notna()
        ]
        .groupby(
            [
                "cycle_id",
                "cycle_type",
            ]
        )[
            "gdd_accumulated"
        ]
        .max()
        .reset_index()
    )

    print(
        grouped
        .groupby(
            "cycle_type"
        )[
            "gdd_accumulated"
        ]
        .agg(
            [
                "count",
                "min",
                "mean",
                "max",
            ]
        )
        .round(1)
    )

    print()
    print(
        "-- Old calendar-year GDD comparison --"
    )

    old_mean = (
        master
        .groupby(
            [
                "plot_id",
                "calendar_year",
            ]
        )[
            "calendar_year_gdd_accumulated"
        ]
        .max()
        .mean()
    )

    new_mean = (
        grouped[
            "gdd_accumulated"
        ].mean()
    )

    print(
        f"Calendar-year mean maximum GDD: "
        f"{old_mean:.1f}"
    )

    print(
        f"Cycle-aware mean maximum GDD: "
        f"{new_mean:.1f}"
    )


# ======================================================================
# SAVE
# ======================================================================

def save_master(
    master
):

    master = master.sort_values(
        [
            "plot_id",
            "date",
        ]
    ).reset_index(
        drop=True
    )

    master.to_csv(
        MASTER_PATH,
        index=False,
        date_format="%Y-%m-%d",
    )

    print()
    print(
        f"Wrote corrected cycle-aware GDD "
        f"back into:\n{MASTER_PATH}"
    )


# ======================================================================
# MAIN
# ======================================================================

def main():

    print("=" * 76)
    print(
        "KIAAR — STEP 06 v3"
    )
    print(
        "Bounded Cycle-Aware GDD"
    )
    print("=" * 76)

    if not os.path.exists(
        MASTER_PATH
    ):

        raise FileNotFoundError(
            MASTER_PATH
        )

    if not os.path.exists(
        CYCLES_PATH
    ):

        raise FileNotFoundError(
            CYCLES_PATH
        )

    master = load_master()

    cycles = load_cycles()

    print()
    print(
        f"Master rows: "
        f"{len(master):,}"
    )

    print(
        f"Usable crop cycles: "
        f"{len(cycles)}"
    )

    validate_cycles(
        cycles
    )

    master = assign_cycles(
        master,
        cycles,
    )

    master = compute_daily_gdd(
        master
    )

    master = compute_cycle_gdd(
        master
    )

    master = compute_calendar_reference(
        master
    )

    summary = validate_cycle_gdd(
        master
    )

    final_sanity(
        master,
        cycles,
    )

    save_master(
        master
    )

    print()
    print("=" * 76)
    print(
        "STEP 06 v3 COMPLETED"
    )
    print("=" * 76)

    print()
    print(
        "Authoritative physiological fields:"
    )

    print(
        "  cycle_id"
    )

    print(
        "  cycle_onset_date"
    )

    print(
        "  cycle_effective_end_date"
    )

    print(
        "  gdd_daily"
    )

    print(
        "  gdd_accumulated"
    )

    print(
        "  days_since_cycle_onset"
    )

    print(
        "  gdd_assignment_status"
    )

    print()
    print(
        "Open cycles are bounded at "
        f"{MAX_CYCLE_DAYS} days."
    )

    print(
        "No open cycle is allowed to accumulate "
        "GDD indefinitely."
    )

    print()
    print(
        "Do not run Step 07 until this output "
        "has been reviewed."
    )


if __name__ == "__main__":
    main()