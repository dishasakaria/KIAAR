from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

BASE = Path(__file__).resolve().parent
PROC = BASE / "data" / "processed"

UNIVERSE = PROC / "disha_feature_universe.csv"
MASTER = PROC / "master_daily.csv"

OUT = PROC / "disha_gdd_recovered.csv"


# ============================================================
# LOAD
# ============================================================

print("Loading Disha feature universe...")

thermal = pd.read_csv(
    UNIVERSE,
    low_memory=False
)

print("Loading master daily GDD/cycle state...")

master = pd.read_csv(
    MASTER,
    low_memory=False,
    usecols=[
        "plot_id",
        "date",
        "gdd_accumulated",
        "days_since_planting",
        "cycle_id",
        "cycle_number",
        "cycle_onset_date",
        "cycle_type",
        "cycle_qc_status",
        "cycle_use_for_gdd",
        "gdd_assignment_status",
        "gdd_start_source",
        "days_since_cycle_onset",
        "physiological_gdd_available",
        "gdd_cycle_progress",
        "growth_stage",
        "growth_stage_code",
    ]
)


# ============================================================
# NORMALIZE
# ============================================================

thermal["plot_id"] = (
    thermal["plot_id"]
    .astype(str)
    .str.strip()
)

master["plot_id"] = (
    master["plot_id"]
    .astype(str)
    .str.strip()
)

thermal["thermal_date"] = pd.to_datetime(
    thermal["thermal_date"],
    errors="coerce"
)

master["date"] = pd.to_datetime(
    master["date"],
    errors="coerce"
)


# ============================================================
# CHECK MASTER
# ============================================================

print("\n=== MASTER GDD AVAILABILITY ===")

for col in [
    "gdd_accumulated",
    "days_since_cycle_onset",
    "gdd_cycle_progress",
    "growth_stage",
    "growth_stage_code",
]:

    print(
        f"{col:35s}",
        int(master[col].notna().sum()),
        "/",
        len(master)
    )


print("\nGDD assignment status:")

print(
    master[
        "gdd_assignment_status"
    ]
    .value_counts(dropna=False)
    .to_string()
)


# ============================================================
# CREATE EXACT PLOT-DATE KEY
# ============================================================

thermal["date_key"] = (
    thermal["thermal_date"]
    .dt.strftime("%Y-%m-%d")
)

master["date_key"] = (
    master["date"]
    .dt.strftime("%Y-%m-%d")
)


# ============================================================
# TARGET MASTER TABLE
# ============================================================

gdd_cols = [
    "plot_id",
    "date_key",
    "gdd_accumulated",
    "days_since_planting",
    "cycle_id",
    "cycle_number",
    "cycle_onset_date",
    "cycle_type",
    "cycle_qc_status",
    "cycle_use_for_gdd",
    "gdd_assignment_status",
    "gdd_start_source",
    "days_since_cycle_onset",
    "physiological_gdd_available",
    "gdd_cycle_progress",
    "growth_stage",
    "growth_stage_code",
]

gdd_master = master[
    gdd_cols
].drop_duplicates(
    ["plot_id", "date_key"]
)


# ============================================================
# EXACT MATCH
# ============================================================

merged = thermal.merge(
    gdd_master,
    on=[
        "plot_id",
        "date_key",
    ],
    how="left",
    suffixes=(
        "_thermal",
        "_master"
    ),
    validate="one_to_one"
)


# ============================================================
# MATCH DIAGNOSTICS
# ============================================================

print(
    "\n=== EXACT DATE MATCH ==="
)

print(
    "Thermal observations:",
    len(merged)
)

print(
    "Exact master-date matches:",
    merged["gdd_accumulated"].notna().sum()
)

print(
    "Still missing GDD:",
    merged["gdd_accumulated"].isna().sum()
)


# ============================================================
# COMPARE EXISTING VS MASTER
# ============================================================

existing_gdd = (
    merged["state_gdd_accumulated"]
    if "state_gdd_accumulated" in merged.columns
    else pd.Series(
        np.nan,
        index=merged.index
    )
)

master_gdd = merged[
    "gdd_accumulated"
]

both = pd.DataFrame(
    {
        "existing": existing_gdd,
        "master": master_gdd,
    }
).dropna()


print(
    "\nRows with both existing and master GDD:",
    len(both)
)

if len(both):

    difference = (
        both["existing"]
        - both["master"]
    ).abs()

    print(
        "Mean absolute difference:",
        difference.mean()
    )

    print(
        "Median absolute difference:",
        difference.median()
    )

    print(
        "Maximum absolute difference:",
        difference.max()
    )


# ============================================================
# RECOVERY CANDIDATES
# ============================================================

recovered = merged.copy()

# Master daily value is preferred where it exists.
recovered["gdd_recovered"] = master_gdd

# Existing state value is kept separately for comparison.
recovered["gdd_existing_state"] = existing_gdd


# ============================================================
# RECOVERY STATUS
# ============================================================

recovered["gdd_recovery_status"] = np.select(
    [
        recovered["gdd_existing_state"].notna()
        & recovered["gdd_recovered"].notna(),

        recovered["gdd_existing_state"].isna()
        & recovered["gdd_recovered"].notna(),

        recovered["gdd_recovered"].isna(),
    ],
    [
        "EXISTING_AND_MASTER",
        "RECOVERED_FROM_MASTER",
        "NO_MASTER_GDD",
    ],
    default="UNKNOWN"
)


# ============================================================
# COUNT RECOVERY
# ============================================================

print(
    "\n=== RECOVERY RESULT ==="
)

print(
    recovered[
        "gdd_recovery_status"
    ]
    .value_counts()
    .to_string()
)


# ============================================================
# OUTPUT
# ============================================================

output_columns = [
    "plot_id",
    "thermal_date",

    "state_growth_stage",
    "state_growth_stage_code",
    "state_gdd_accumulated",
    "state_days_since_cycle_onset",
    "gdd_cycle_progress",

    "gdd_accumulated",
    "days_since_planting",
    "cycle_id",
    "cycle_number",
    "cycle_onset_date",
    "cycle_type",
    "cycle_qc_status",
    "cycle_use_for_gdd",
    "gdd_assignment_status",
    "gdd_start_source",
    "days_since_cycle_onset",
    "physiological_gdd_available",
    "growth_stage",
    "growth_stage_code",

    "gdd_recovered",
    "gdd_existing_state",
    "gdd_recovery_status",
]

output_columns = [
    c for c in output_columns
    if c in recovered.columns
]

out = recovered[
    output_columns
].copy()

out.to_csv(
    OUT,
    index=False
)


print(
    "\nOutput:"
)

print(OUT)