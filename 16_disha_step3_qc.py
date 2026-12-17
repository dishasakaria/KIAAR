from pathlib import Path
import pandas as pd
import numpy as np

BASE = Path(__file__).resolve().parent
PROC = BASE / "data" / "processed"

OLM = PROC / "openlandmap_soil.csv"
S1_MONTHLY = PROC / "sentinel1_soil_moisture_monthly.csv"
S1_WEEKLY = PROC / "sentinel1_plot_weekly.csv"
LAI = PROC / "sentinel2_lai_monthly.csv"
S2 = PROC / "ndvi_ndwi_monthly.csv"
S2_RE = PROC / "disha_s2_rededge_monthly.csv"
SOIL = PROC / "soil_properties.csv"


def safe_corr(a, b):
    d = pd.concat([a, b], axis=1).dropna()
    if len(d) < 3:
        return np.nan
    return d.iloc[:, 0].corr(d.iloc[:, 1])


def describe(df, cols):
    rows = []

    for c in cols:
        if c not in df.columns:
            continue

        s = pd.to_numeric(df[c], errors="coerce")

        rows.append({
            "feature": c,
            "rows": len(df),
            "non_null": int(s.notna().sum()),
            "missing_pct": float(s.isna().mean() * 100),
            "min": s.min(),
            "p01": s.quantile(0.01),
            "median": s.median(),
            "mean": s.mean(),
            "p99": s.quantile(0.99),
            "max": s.max(),
            "std": s.std(),
        })

    return pd.DataFrame(rows)


def main():
    print("Loading files...")

    olm = pd.read_csv(OLM)
    s1m = pd.read_csv(S1_MONTHLY)
    s1w = pd.read_csv(S1_WEEKLY)
    lai = pd.read_csv(LAI)
    s2 = pd.read_csv(S2)
    s2re = pd.read_csv(S2_RE)
    soil = pd.read_csv(SOIL)

    # ---------------------------------------------------------
    # 1. Basic file audit
    # ---------------------------------------------------------
    audit = []

    for name, df in [
        ("openlandmap_soil", olm),
        ("sentinel1_monthly", s1m),
        ("sentinel1_weekly", s1w),
        ("sentinel2_lai", lai),
        ("sentinel2_old", s2),
        ("sentinel2_rededge", s2re),
        ("soilgrids", soil),
    ]:
        audit.append({
            "dataset": name,
            "rows": len(df),
            "columns": len(df.columns),
            "unique_plots": df["plot_id"].nunique() if "plot_id" in df else np.nan,
        })

    pd.DataFrame(audit).to_csv(
        PROC / "disha_step3_dataset_audit.csv",
        index=False
    )

    # ---------------------------------------------------------
    # 2. OpenLandMap QC
    # ---------------------------------------------------------
    olm_summary = describe(
        olm,
        [
            "olm_clay",
            "olm_sand",
            "olm_soc",
            "olm_bulkdensity",
            "olm_ph",
            "olm_fc_33kpa",
        ],
    )

    olm_summary.to_csv(
        PROC / "disha_openlandmap_qc.csv",
        index=False
    )

    # ---------------------------------------------------------
    # 3. LAI QC
    # ---------------------------------------------------------
    lai_summary = describe(
        lai,
        ["lai_mean", "lai_count"]
    )

    lai_summary.to_csv(
        PROC / "disha_lai_qc.csv",
        index=False
    )

    # ---------------------------------------------------------
    # 4. Sentinel-2 red-edge QC
    # ---------------------------------------------------------
    rededge_summary = describe(
        s2re,
        [
            "ndvi_s2cloudless_mean",
            "ndwi_s2cloudless_mean",
            "ndre_b5_mean",
            "ndre_b6_mean",
            "ndre_b7_mean",
            "rededge_b5_mean",
            "rededge_b6_mean",
            "rededge_b7_mean",
            "nir_b8a_mean",
            "valid_20m_pixels",
        ],
    )

    rededge_summary.to_csv(
        PROC / "disha_rededge_qc.csv",
        index=False
    )

    # ---------------------------------------------------------
    # 5. LAI / NDVI / NDRE correlations
    # ---------------------------------------------------------
    lai2 = lai.copy()

    s2re2 = s2re.copy()

    lai2["key"] = (
        lai2["plot_id"].astype(str)
        + "_"
        + lai2["year"].astype(str)
        + "_"
        + lai2["month"].astype(str)
    )

    s2re2["key"] = (
        s2re2["plot_id"].astype(str)
        + "_"
        + s2re2["year"].astype(str)
        + "_"
        + s2re2["month"].astype(str)
    )

    vegetation = lai2.merge(
        s2re2,
        on=["key", "plot_id", "year", "month"],
        how="inner"
    )

    corr_rows = []

    candidates = [
        "ndvi_s2cloudless_mean",
        "ndre_b5_mean",
        "ndre_b6_mean",
        "ndre_b7_mean",
    ]

    for c in candidates:
        corr_rows.append({
            "feature": c,
            "vs_lai_correlation": safe_corr(
                vegetation[c],
                vegetation["lai_mean"]
            )
        })

    pd.DataFrame(corr_rows).to_csv(
        PROC / "disha_lai_vs_spectral_correlation.csv",
        index=False
    )

    # ---------------------------------------------------------
    # 6. Existing NDVI / NDWI vs LAI
    # ---------------------------------------------------------
    s2x = s2.copy()

    s2x["key"] = (
        s2x["plot_id"].astype(str)
        + "_"
        + s2x["year"].astype(str)
        + "_"
        + s2x["month"].astype(str)
    )

    veg_old = lai2.merge(
        s2x,
        on=["key", "plot_id", "year", "month"],
        how="inner"
    )

    old_corr = pd.DataFrame([
        {
            "feature": "ndvi_mean",
            "vs_lai_correlation":
                safe_corr(veg_old["ndvi_mean"], veg_old["lai_mean"])
        },
        {
            "feature": "ndwi_mean",
            "vs_lai_correlation":
                safe_corr(veg_old["ndwi_mean"], veg_old["lai_mean"])
        },
    ])

    old_corr.to_csv(
        PROC / "disha_lai_vs_existing_spectral.csv",
        index=False
    )

    # ---------------------------------------------------------
    # 7. Sentinel-1 monthly basic QC
    # ---------------------------------------------------------
    s1_summary = describe(
        s1m,
        [
            "vv_backscatter_db",
            "vv_count",
        ],
    )

    s1_summary.to_csv(
        PROC / "disha_s1_monthly_qc.csv",
        index=False
    )

    print("\nStep 3A QC completed.")
    print("Outputs written to:")
    print(PROC / "disha_step3_dataset_audit.csv")
    print(PROC / "disha_openlandmap_qc.csv")
    print(PROC / "disha_lai_qc.csv")
    print(PROC / "disha_rededge_qc.csv")
    print(PROC / "disha_lai_vs_spectral_correlation.csv")
    print(PROC / "disha_lai_vs_existing_spectral.csv")
    print(PROC / "disha_s1_monthly_qc.csv")


if __name__ == "__main__":
    main()