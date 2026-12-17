from pathlib import Path

import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parent
PROC = BASE / "data" / "processed"

MONTHLY = PROC / "sentinel1_soil_moisture_monthly.csv"
WEEKLY = PROC / "sentinel1_plot_weekly.csv"

OUTPUT = PROC / "disha_s1_redundancy.csv"
SUMMARY = PROC / "disha_s1_redundancy_summary.csv"


# ============================================================
# LOAD
# ============================================================

print("Loading Sentinel-1 monthly...")
monthly = pd.read_csv(MONTHLY)

print("Loading Sentinel-1 weekly...")
weekly = pd.read_csv(WEEKLY)


# ============================================================
# MONTHLY DATA
# ============================================================

monthly["year"] = monthly["year"].astype(int)
monthly["month"] = monthly["month"].astype(int)

monthly["month_key"] = (
    monthly["year"].astype(str)
    + "-"
    + monthly["month"].astype(str).str.zfill(2)
)


# ============================================================
# WEEKLY → MONTHLY
# ============================================================

weekly["week_start"] = pd.to_datetime(
    weekly["week_start"],
    errors="coerce"
)

weekly["year"] = weekly["week_start"].dt.year
weekly["month"] = weekly["week_start"].dt.month

print("\nWeekly rows:", len(weekly))
print("Monthly rows:", len(monthly))


# ------------------------------------------------------------
# Aggregate weekly observations to monthly plot level
# ------------------------------------------------------------

weekly_monthly = (
    weekly
    .groupby(
        ["plot_id", "year", "month"],
        as_index=False
    )
    .agg(
        weekly_vv_mean_db=(
            "vv_mean_db",
            "mean"
        ),

        weekly_vv_median_db=(
            "vv_median_db",
            "mean"
        ),

        weekly_vh_mean_db=(
            "vh_mean_db",
            "mean"
        ),

        weekly_vv_vh_ratio_db=(
            "vv_vh_ratio_mean_db",
            "mean"
        ),

        weekly_scene_count=(
            "scene_count",
            "sum"
        ),

        weekly_valid_pixel_count=(
            "valid_pixel_count",
            "sum"
        ),
    )
)


# ============================================================
# MERGE
# ============================================================

comparison = monthly.merge(
    weekly_monthly,
    on=["plot_id", "year", "month"],
    how="inner"
)

print(
    "\nPaired plot-month observations:",
    len(comparison)
)


# ============================================================
# DIFFERENCES
# ============================================================

comparison["vv_difference_db"] = (
    comparison["vv_backscatter_db"]
    - comparison["weekly_vv_mean_db"]
)

comparison["vv_abs_difference_db"] = (
    comparison["vv_difference_db"]
    .abs()
)


# ============================================================
# CORRELATIONS
# ============================================================

pairs = comparison.dropna(
    subset=[
        "vv_backscatter_db",
        "weekly_vv_mean_db"
    ]
).copy()

pearson = pairs[
    "vv_backscatter_db"
].corr(
    pairs["weekly_vv_mean_db"]
)

spearman = (
    pairs["vv_backscatter_db"]
    .rank()
    .corr(
        pairs["weekly_vv_mean_db"].rank()
    )
)


# ============================================================
# MONTHLY SUMMARY
# ============================================================

monthly_rows = []

for (year, month), g in comparison.groupby(
    ["year", "month"]
):

    p = g.dropna(
        subset=[
            "vv_backscatter_db",
            "weekly_vv_mean_db"
        ]
    )

    if len(p) >= 3:

        p_corr = p[
            "vv_backscatter_db"
        ].corr(
            p["weekly_vv_mean_db"]
        )

        p_spearman = (
            p["vv_backscatter_db"]
            .rank()
            .corr(
                p["weekly_vv_mean_db"].rank()
            )
        )

    else:
        p_corr = np.nan
        p_spearman = np.nan

    monthly_rows.append(
        {
            "year": year,
            "month": month,
            "paired_plots": len(p),
            "pearson_r": p_corr,
            "spearman_r": p_spearman,
            "mean_abs_difference_db":
                p["vv_abs_difference_db"].mean()
                if len(p) else np.nan,
            "monthly_mean_vv":
                p["vv_backscatter_db"].mean()
                if len(p) else np.nan,
            "weekly_monthly_mean_vv":
                p["weekly_vv_mean_db"].mean()
                if len(p) else np.nan,
        }
    )


monthly_summary = pd.DataFrame(
    monthly_rows
)


# ============================================================
# WRITE DETAILED COMPARISON
# ============================================================

comparison.to_csv(
    OUTPUT,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

summary = pd.DataFrame(
    [
        {
            "monthly_rows": len(monthly),
            "weekly_rows": len(weekly),
            "weekly_monthly_rows": len(weekly_monthly),
            "paired_rows": len(comparison),

            "paired_vv_rows": len(pairs),

            "monthly_unique_plots":
                monthly["plot_id"].nunique(),

            "weekly_unique_plots":
                weekly["plot_id"].nunique(),

            "pearson_r":
                pearson,

            "spearman_r":
                spearman,

            "mean_abs_difference_db":
                pairs["vv_abs_difference_db"].mean(),

            "median_abs_difference_db":
                pairs["vv_abs_difference_db"].median(),
        }
    ]
)

summary.to_csv(
    SUMMARY,
    index=False
)

monthly_summary.to_csv(
    PROC / "disha_s1_redundancy_monthly.csv",
    index=False
)


# ============================================================
# PRINT
# ============================================================

print("\n=== SENTINEL-1 REDUNDANCY ===")

print(
    summary.to_string(index=False)
)

print("\nWorst months by absolute difference:")

print(
    monthly_summary
    .sort_values(
        "mean_abs_difference_db",
        ascending=False
    )
    .head(12)
    .to_string(index=False)
)

print("\nOutputs:")
print(OUTPUT)
print(SUMMARY)
print(
    PROC / "disha_s1_redundancy_monthly.csv"
)