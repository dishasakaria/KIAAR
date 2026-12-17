from pathlib import Path
import pandas as pd
import numpy as np

BASE = Path(__file__).resolve().parent
PROC = BASE / "data" / "processed"

OLD = PROC / "ndvi_ndwi_monthly.csv"
NEW = PROC / "disha_s2_rededge_monthly.csv"

OUT = PROC / "disha_s2_quality_comparison.csv"
SUMMARY = PROC / "disha_s2_quality_summary.csv"
MONSOON = PROC / "disha_s2_monsoon_comparison.csv"


def main():
    old = pd.read_csv(OLD)
    new = pd.read_csv(NEW)

    old["key"] = (
        old["plot_id"].astype(str)
        + "_"
        + old["year"].astype(str)
        + "_"
        + old["month"].astype(str)
    )

    new["key"] = (
        new["plot_id"].astype(str)
        + "_"
        + new["year"].astype(str)
        + "_"
        + new["month"].astype(str)
    )

    old2 = old[
        [
            "key",
            "plot_id",
            "year",
            "month",
            "ndvi_mean",
            "ndvi_count",
            "ndwi_mean",
            "ndwi_count",
        ]
    ].copy()

    new2 = new[
        [
            "key",
            "plot_id",
            "year",
            "month",
            "ndvi_s2cloudless_mean",
            "ndwi_s2cloudless_mean",
            "ndre_b5_mean",
            "ndre_b6_mean",
            "ndre_b7_mean",
            "valid_20m_pixels",
        ]
    ].copy()

    df = old2.merge(
        new2,
        on=["key", "plot_id", "year", "month"],
        how="outer",
        indicator=True,
    )

    df["ndvi_diff"] = (
        df["ndvi_s2cloudless_mean"] - df["ndvi_mean"]
    )

    df["ndwi_diff"] = (
        df["ndwi_s2cloudless_mean"] - df["ndwi_mean"]
    )

    df["ndvi_abs_diff"] = df["ndvi_diff"].abs()
    df["ndwi_abs_diff"] = df["ndwi_diff"].abs()

    df["old_valid"] = df["ndvi_count"].fillna(0) > 0
    df["new_valid"] = df["valid_20m_pixels"].fillna(0) > 0

    # Coverage comparison
    df["new_has_more_than_5_pixels"] = (
        df["valid_20m_pixels"].fillna(0) >= 5
    )

    df.to_csv(OUT, index=False)

    # Overall metrics
    paired = df[df["_merge"] == "both"].copy()

    ndvi_pair = paired.dropna(
        subset=["ndvi_mean", "ndvi_s2cloudless_mean"]
    )
    ndwi_pair = paired.dropna(
        subset=["ndwi_mean", "ndwi_s2cloudless_mean"]
    )

    def corr(a, b):
        if len(a) < 2:
            return np.nan
        return a.corr(b)

    summary = {
        "old_rows": len(old),
        "new_rows": len(new),
        "paired_rows": len(paired),
        "old_unique_plots": old["plot_id"].nunique(),
        "new_unique_plots": new["plot_id"].nunique(),

        "old_valid_rows": int((old["ndvi_count"] > 0).sum()),
        "new_valid_rows": int((new["valid_20m_pixels"] > 0).sum()),

        "ndvi_correlation": corr(
            ndvi_pair["ndvi_mean"],
            ndvi_pair["ndvi_s2cloudless_mean"],
        ),

        "ndwi_correlation": corr(
            ndwi_pair["ndwi_mean"],
            ndwi_pair["ndwi_s2cloudless_mean"],
        ),

        "ndvi_mean_abs_difference":
            ndvi_pair["ndvi_abs_diff"].mean(),

        "ndwi_mean_abs_difference":
            ndwi_pair["ndwi_abs_diff"].mean(),

        "ndvi_median_abs_difference":
            ndvi_pair["ndvi_abs_diff"].median(),

        "ndwi_median_abs_difference":
            ndwi_pair["ndwi_abs_diff"].median(),
    }

    pd.DataFrame([summary]).to_csv(SUMMARY, index=False)

    # Month-wise comparison
    month_rows = []

    for month in range(1, 13):
        m = paired[paired["month"] == month]

        n = m.dropna(
            subset=["ndvi_mean", "ndvi_s2cloudless_mean"]
        )

        w = m.dropna(
            subset=["ndwi_mean", "ndwi_s2cloudless_mean"]
        )

        month_rows.append(
            {
                "month": month,
                "paired_rows": len(m),

                "old_valid_fraction":
                    m["old_valid"].mean()
                    if len(m) else np.nan,

                "new_valid_fraction":
                    m["new_valid"].mean()
                    if len(m) else np.nan,

                "new_ge_5_pixels_fraction":
                    m["new_has_more_than_5_pixels"].mean()
                    if len(m) else np.nan,

                "ndvi_corr":
                    corr(
                        n["ndvi_mean"],
                        n["ndvi_s2cloudless_mean"],
                    ),

                "ndvi_mae":
                    n["ndvi_abs_diff"].mean(),

                "ndwi_corr":
                    corr(
                        w["ndwi_mean"],
                        w["ndwi_s2cloudless_mean"],
                    ),

                "ndwi_mae":
                    w["ndwi_abs_diff"].mean(),
            }
        )

    month_df = pd.DataFrame(month_rows)
    month_df.to_csv(MONSOON, index=False)

    print("Comparison complete.")
    print(f"Overall: {OUT}")
    print(f"Summary: {SUMMARY}")
    print(f"Monthly: {MONSOON}")


if __name__ == "__main__":
    main()