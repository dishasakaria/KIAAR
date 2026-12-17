from pathlib import Path
import pandas as pd
import numpy as np

BASE = Path(__file__).resolve().parent
P = BASE / "data" / "processed"

lai = pd.read_csv(P / "disha_s2_lai_monthly.csv")
ndvi = pd.read_csv(P / "ndvi_ndwi_monthly.csv")
rededge = pd.read_csv(P / "disha_s2_rededge_monthly.csv")


# ------------------------------------------------------------
# Basic LAI statistics
# ------------------------------------------------------------

print("\n=== LAI BASIC QC ===")

print("Rows:", len(lai))
print("Unique plots:", lai["plot_id"].nunique())
print("Non-null LAI:", lai["lai_mean"].notna().sum())
print("Missing LAI:", lai["lai_mean"].isna().sum())

s = lai["lai_mean"].dropna()

print("\nLAI statistics:")
print(s.describe())

print("\nLAI <= 0:", (s <= 0).sum())
print("LAI > 6:", (s > 6).sum())
print("LAI > 8:", (s > 8).sum())

# ------------------------------------------------------------
# Month coverage
# ------------------------------------------------------------

monthly = (
    lai.groupby(["year", "month"])
       .agg(
           plots=("plot_id", "nunique"),
           valid_lai=("lai_mean", lambda x: x.notna().sum()),
           median_lai=("lai_mean", "median"),
           mean_lai=("lai_mean", "mean")
       )
       .reset_index()
)

monthly["coverage_fraction"] = (
    monthly["valid_lai"] / 80
)

monthly.to_csv(
    P / "disha_lai_monthly_qc.csv",
    index=False
)

print("\nLowest-coverage months:")
print(
    monthly
    .sort_values("coverage_fraction")
    .head(15)
    .to_string(index=False)
)


# ------------------------------------------------------------
# Plot-level coverage
# ------------------------------------------------------------

plot_cov = (
    lai.groupby("plot_id")
       .agg(
           total_months=("lai_mean", "size"),
           valid_months=("lai_mean", lambda x: x.notna().sum())
       )
       .reset_index()
)

plot_cov["coverage_fraction"] = (
    plot_cov["valid_months"] /
    plot_cov["total_months"]
)

plot_cov.to_csv(
    P / "disha_lai_plot_coverage.csv",
    index=False
)


# ------------------------------------------------------------
# LAI vs existing NDVI
# ------------------------------------------------------------

lai2 = lai.copy()
ndvi2 = ndvi.copy()

lai2["key"] = (
    lai2["plot_id"].astype(str)
    + "_"
    + lai2["year"].astype(str)
    + "_"
    + lai2["month"].astype(str)
)

ndvi2["key"] = (
    ndvi2["plot_id"].astype(str)
    + "_"
    + ndvi2["year"].astype(str)
    + "_"
    + ndvi2["month"].astype(str)
)

old = lai2.merge(
    ndvi2,
    on=["key", "plot_id", "year", "month"],
    how="inner"
)

print("\n=== LAI VS EXISTING NDVI ===")

pair = old.dropna(
    subset=["lai_mean", "ndvi_mean"]
)

print("Paired observations:", len(pair))

print(
    "Pearson correlation:",
    pair["lai_mean"].corr(pair["ndvi_mean"])
)

lai_rank = pair["lai_mean"].rank(method="average")
ndvi_rank = pair["ndvi_mean"].rank(method="average")

spearman_r = lai_rank.corr(ndvi_rank)

print(
    "Spearman correlation:",
    spearman_r
)


# ------------------------------------------------------------
# LAI vs new NDRE candidates
# ------------------------------------------------------------

red2 = rededge.copy()

red2["key"] = (
    red2["plot_id"].astype(str)
    + "_"
    + red2["year"].astype(str)
    + "_"
    + red2["month"].astype(str)
)

veg = lai2.merge(
    red2,
    on=["key", "plot_id", "year", "month"],
    how="inner"
)

print("\n=== LAI VS NDRE ===")

rows = []

for feature in [
    "ndre_b5_mean",
    "ndre_b6_mean",
    "ndre_b7_mean",
]:

    pair = veg.dropna(
        subset=["lai_mean", feature]
    )

    lai_rank = pair["lai_mean"].rank(method="average")
    feature_rank = pair[feature].rank(method="average")
    spearman_r = lai_rank.corr(feature_rank)
    rows.append(
        {
            "feature": feature,
            "n": len(pair),
            "pearson_r":
                pair["lai_mean"].corr(pair[feature]),
            "spearman_r":
                spearman_r,
        }
    )
    

corr = pd.DataFrame(rows)

print(corr.to_string(index=False))

corr.to_csv(
    P / "disha_lai_ndre_correlations.csv",
    index=False
)

print("\nQC files written.")