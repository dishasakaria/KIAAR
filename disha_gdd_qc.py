from pathlib import Path
import pandas as pd


BASE = Path(__file__).resolve().parent
PROC = BASE / "data" / "processed"

INPUT = PROC / "disha_feature_universe.csv"
OUTPUT = PROC / "disha_gdd_qc.csv"


df = pd.read_csv(
    INPUT,
    low_memory=False
)

df["thermal_date"] = pd.to_datetime(
    df["thermal_date"],
    errors="coerce"
)

print("Rows:", len(df))
print("Plots:", df["plot_id"].nunique())


# ============================================================
# BASIC GDD COVERAGE
# ============================================================

print("\n=== GDD COVERAGE ===")

for col in [
    "state_growth_stage_code",
    "state_gdd_accumulated",
    "state_days_since_cycle_onset",
]:

    print(
        col,
        ":",
        df[col].notna().sum(),
        "/",
        len(df)
    )


# ============================================================
# COVERAGE BY YEAR
# ============================================================

df["year"] = df["thermal_date"].dt.year

year_qc = (
    df.groupby("year")
      .agg(
          rows=("plot_id", "size"),
          stage_valid=(
              "state_growth_stage_code",
              lambda x: x.notna().sum()
          ),
          gdd_valid=(
              "state_gdd_accumulated",
              lambda x: x.notna().sum()
          ),
          cycle_age_valid=(
              "state_days_since_cycle_onset",
              lambda x: x.notna().sum()
          ),
      )
      .reset_index()
)

year_qc["gdd_coverage"] = (
    year_qc["gdd_valid"]
    / year_qc["rows"]
)

print("\n=== YEARLY ===")
print(year_qc.to_string(index=False))


# ============================================================
# COVERAGE BY CROP STAGE
# ============================================================

stage_qc = (
    df.groupby(
        "state_growth_stage",
        dropna=False
    )
    .agg(
        rows=("plot_id", "size"),
        gdd_valid=(
            "state_gdd_accumulated",
            lambda x: x.notna().sum()
        ),
        cycle_age_valid=(
            "state_days_since_cycle_onset",
            lambda x: x.notna().sum()
        ),
    )
    .reset_index()
)

stage_qc["gdd_coverage"] = (
    stage_qc["gdd_valid"]
    / stage_qc["rows"]
)

print("\n=== BY GROWTH STAGE ===")
print(stage_qc.to_string(index=False))


# ============================================================
# MISSING GDD VS STAGE
# ============================================================

missing_gdd = df[
    df["state_gdd_accumulated"].isna()
].copy()

print(
    "\nMissing GDD observations:",
    len(missing_gdd)
)

print("\nGrowth-stage distribution among missing GDD:")

print(
    missing_gdd[
        "state_growth_stage"
    ]
    .value_counts(dropna=False)
    .to_string()
)


# ============================================================
# SAMPLE
# ============================================================

print("\nFirst missing-GDD observations:")

print(
    missing_gdd[
        [
            "plot_id",
            "thermal_date",
            "state_growth_stage",
            "state_growth_stage_code",
            "state_gdd_accumulated",
            "state_days_since_cycle_onset",
        ]
    ]
    .head(20)
    .to_string(index=False)
)


# ============================================================
# SAVE
# ============================================================

qc = pd.concat(
    [
        year_qc.assign(
            grouping="year"
        ),
        stage_qc.assign(
            grouping="growth_stage"
        )
    ],
    ignore_index=True,
    sort=False
)

qc.to_csv(
    OUTPUT,
    index=False
)

print(
    "\nOutput:",
    OUTPUT
)