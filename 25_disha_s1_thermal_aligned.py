from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

BASE = Path(__file__).resolve().parent
PROC = BASE / "data" / "processed"

THERMAL = PROC / "landsat_thermal_enhanced.csv"
S1_WEEKLY = PROC / "sentinel1_plot_weekly.csv"

OUT = PROC / "disha_s1_thermal_aligned.csv"


# ============================================================
# LOAD
# ============================================================

print("Loading Landsat thermal observations...")

thermal = pd.read_csv(
    THERMAL,
    low_memory=False
)

print("Loading Sentinel-1 weekly data...")

s1 = pd.read_csv(
    S1_WEEKLY,
    low_memory=False
)


# ============================================================
# CHECK COLUMNS
# ============================================================

print("\nThermal columns:")
print(thermal.columns.tolist())

print("\nSentinel-1 columns:")
print(s1.columns.tolist())


# ============================================================
# THERMAL DATE
# ============================================================

# Prefer an explicit observation/date column.
thermal_date_candidates = [
    "date",
    "scene_date",
    "landsat_date",
    "observation_date",
    "acquisition_date",
]

thermal_date_col = None

for c in thermal_date_candidates:
    if c in thermal.columns:
        thermal_date_col = c
        break

if thermal_date_col is None:
    raise RuntimeError(
        "Could not find a thermal observation date column."
    )

print(
    "\nUsing thermal date column:",
    thermal_date_col
)

thermal["thermal_date"] = pd.to_datetime(
    thermal[thermal_date_col],
    errors="coerce"
)


# ============================================================
# SENTINEL-1 DATE
# ============================================================

if "week_end" in s1.columns:

    # Use the end of the reporting week as the observation date.
    s1["sar_date"] = pd.to_datetime(
        s1["week_end"],
        errors="coerce"
    )

elif "week_start" in s1.columns:

    s1["sar_date"] = pd.to_datetime(
        s1["week_start"],
        errors="coerce"
    )

else:

    raise RuntimeError(
        "Could not find week_start or week_end in Sentinel-1 file."
    )


# ============================================================
# NUMERIC CONVERSION
# ============================================================

sar_numeric = [
    "vv_mean_db",
    "vv_median_db",
    "vh_mean_db",
    "vh_median_db",
    "vv_vh_ratio_mean_db",
    "vv_vh_ratio_median_db",
    "scene_count",
    "valid_pixel_count",
]

for c in sar_numeric:

    if c in s1.columns:

        s1[c] = pd.to_numeric(
            s1[c],
            errors="coerce"
        )


# ============================================================
# SORT
# ============================================================

thermal = thermal.sort_values(
    ["plot_id", "thermal_date"]
).reset_index(drop=True)

s1 = s1.sort_values(
    ["plot_id", "sar_date"]
).reset_index(drop=True)


# ============================================================
# WITHIN-PLOT HISTORICAL SAR BASELINE
# ============================================================

# Calculate robust plot-specific median and MAD
# from the entire available weekly VV history.

sar_baseline = (
    s1.groupby("plot_id")["vv_mean_db"]
      .agg(
          sar_vv_median="median",
          sar_vv_mad=lambda x:
              np.median(
                  np.abs(
                      x.dropna()
                      - np.median(x.dropna())
                  )
              )
      )
      .reset_index()
)

s1 = s1.merge(
    sar_baseline,
    on="plot_id",
    how="left"
)

# Robust z-score
# 1.4826 scales MAD to approximate standard deviation
# under a normal distribution.

s1["sar_vv_robust_z"] = np.nan

valid_mad = (
    s1["sar_vv_mad"].notna()
    & (s1["sar_vv_mad"] > 0)
)

s1.loc[valid_mad, "sar_vv_robust_z"] = (
    s1.loc[valid_mad, "vv_mean_db"]
    - s1.loc[valid_mad, "sar_vv_median"]
) / (
    1.4826
    * s1.loc[valid_mad, "sar_vv_mad"]
)


# ============================================================
# TEMPORAL SAR CHANGES
# ============================================================

# ============================================================
# TEMPORAL SAR CHANGES
# ============================================================

s1 = s1.sort_values(
    ["plot_id", "sar_date"]
).reset_index(drop=True)

# Previous weekly observation
s1["sar_vv_change_7d"] = (
    s1["vv_mean_db"]
    - s1.groupby("plot_id")["vv_mean_db"].shift(1)
)

s1["sar_vh_change_7d"] = (
    s1["vh_mean_db"]
    - s1.groupby("plot_id")["vh_mean_db"].shift(1)
)

# Approximately four weekly observations earlier
s1["sar_vv_change_28d"] = (
    s1["vv_mean_db"]
    - s1.groupby("plot_id")["vv_mean_db"].shift(4)
)

s1["sar_vh_change_28d"] = (
    s1["vh_mean_db"]
    - s1.groupby("plot_id")["vh_mean_db"].shift(4)
)


# ============================================================
# CANDIDATE SAR COLUMNS
# ============================================================

candidate_sar = [
    "sar_date",
    "vv_mean_db",
    "vh_mean_db",
    "vv_vh_ratio_mean_db",
    "sar_vv_change_7d",
    "sar_vv_change_28d",
    "sar_vh_change_7d",
    "sar_vh_change_28d",
    "sar_vv_median",
    "sar_vv_robust_z",
    "scene_count",
    "valid_pixel_count",
]


candidate_sar = [
    c for c in candidate_sar
    if c in s1.columns
]


# ============================================================
# RENAME FOR CLEARNESS
# ============================================================

rename_map = {
    "vv_mean_db": "sar_vv_recent",
    "vh_mean_db": "sar_vh_recent",
    "vv_vh_ratio_mean_db":
        "sar_vv_vh_ratio_recent",
    "scene_count":
        "sar_scene_count",
    "valid_pixel_count":
        "sar_valid_pixel_count",
}

s1_small = s1[
    ["plot_id"] + candidate_sar
].copy()

s1_small = s1_small.rename(
    columns=rename_map
)


# ============================================================
# AS-OF MERGE — PER PLOT
# ============================================================

print("\nAligning weekly SAR to Landsat dates...")

aligned_parts = []

thermal_plot_ids = (
    thermal["plot_id"]
    .dropna()
    .astype(str)
    .unique()
)

print(
    "Thermal plots to align:",
    len(thermal_plot_ids)
)

for plot_id in thermal_plot_ids:

    thermal_plot = thermal[
        thermal["plot_id"].astype(str) == plot_id
    ].copy()

    sar_plot = s1_small[
        s1_small["plot_id"].astype(str) == plot_id
    ].copy()

    thermal_plot = thermal_plot.sort_values(
        "thermal_date"
    ).reset_index(drop=True)

    sar_plot = sar_plot.sort_values(
        "sar_date"
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # No SAR available for this plot
    # --------------------------------------------------------

    if sar_plot.empty:

        thermal_plot = thermal_plot.copy()

        for col in s1_small.columns:

            if col in ["plot_id", "sar_date"]:
                continue

            thermal_plot[col] = np.nan

        thermal_plot["sar_date"] = pd.NaT

        aligned_parts.append(
            thermal_plot
        )

        continue

    # --------------------------------------------------------
    # Remove plot_id from right side because it is already
    # fixed by this per-plot loop.
    # --------------------------------------------------------

    sar_for_merge = sar_plot.drop(
        columns=["plot_id"]
    ).copy()

    # --------------------------------------------------------
    # Backward/as-of alignment
    #
    # For each Landsat thermal observation, select the
    # most recent Sentinel-1 observation at or before it.
    # --------------------------------------------------------

    merged_plot = pd.merge_asof(
        thermal_plot,
        sar_for_merge,
        left_on="thermal_date",
        right_on="sar_date",
        direction="backward",
        allow_exact_matches=True,
    )

    # Explicitly preserve plot identifier
    merged_plot["plot_id"] = plot_id

    aligned_parts.append(
        merged_plot
    )


# ------------------------------------------------------------
# Combine every plot
# ------------------------------------------------------------

if not aligned_parts:
    raise RuntimeError(
        "No thermal plots were aligned."
    )

aligned = pd.concat(
    aligned_parts,
    ignore_index=True
)

# Put thermal observations back into chronological order
aligned = aligned.sort_values(
    ["plot_id", "thermal_date"]
).reset_index(drop=True)

print(
    "Aligned rows:",
    len(aligned)
)

print(
    "Aligned plots:",
    aligned["plot_id"].nunique()
)


# ============================================================
# DAYS SINCE SAR
# ============================================================

aligned["days_since_sar"] = (
    aligned["thermal_date"]
    - aligned["sar_date"]
).dt.total_seconds() / 86400.0


# ============================================================
# QUALITY FLAG
# ============================================================

def sar_freshness(days):

    if pd.isna(days):
        return "NO_SAR"

    if days <= 3:
        return "VERY_RECENT"

    if days <= 7:
        return "RECENT"

    if days <= 14:
        return "OLDER"

    return "STALE"


aligned["sar_freshness"] = (
    aligned["days_since_sar"]
    .apply(sar_freshness)
)


# ============================================================
# FINAL SORT
# ============================================================

aligned = aligned.sort_values(
    ["plot_id", "thermal_date"]
).reset_index(drop=True)


# ============================================================
# SAVE
# ============================================================

aligned.to_csv(
    OUT,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

print("\n=== SAR THERMAL ALIGNMENT ===")

print(
    "Thermal observations:",
    len(aligned)
)

print(
    "Rows with SAR:",
    aligned["sar_date"].notna().sum()
)

print(
    "Rows without SAR:",
    aligned["sar_date"].isna().sum()
)

print(
    "\nDays since SAR:"
)

print(
    aligned["days_since_sar"]
    .describe()
    .to_string()
)

print(
    "\nFreshness:"
)

print(
    aligned["sar_freshness"]
    .value_counts(dropna=False)
    .to_string()
)

print(
    "\nOutput:"
)

print(OUT)


# ============================================================
# CLEAN HELPER
# ============================================================

# Remove helper column before final rewrite.


aligned.to_csv(
    OUT,
    index=False
)