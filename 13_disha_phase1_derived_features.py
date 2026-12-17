"""
Disha Phase 1 — derive additional remote-sensing features from EXISTING data only.

No internet / Earth Engine / sensor data required.
Reads:
  data/processed/sentinel1_plot_weekly.csv
  data/processed/ndvi_ndwi_weekly_phenology.csv
  data/processed/landsat_thermal_enhanced.csv
  data/processed/landsat_cwsi_monthly.csv

Writes:
  data/processed/disha_sentinel1_weekly_enhanced.csv
  data/processed/disha_weekly_spectral_anomalies.csv
  data/processed/disha_thermal_anomalies.csv
  data/processed/disha_thermal_coverage_audit.csv

Design:
  - Preserve original inputs unchanged.
  - Derived anomaly uses plot x calendar-month historical median/MAD.
  - Robust z = (current - historical_median)/(1.4826*MAD).
  - No claim of field calibration / ground truth.
"""

from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path("data/processed")


def robust_z_grouped(group: pd.Series) -> pd.Series:
    if group.notna().sum() < 5:
        return pd.Series(np.nan, index=group.index)
    med = group.median()
    mad = (group - med).abs().median()
    if pd.isna(mad) or mad <= 1e-6:
        return pd.Series(np.nan, index=group.index)
    return (group - med) / (1.4826 * mad)


def add_s1_features():
    src = BASE / "sentinel1_plot_weekly.csv"
    out = BASE / "disha_sentinel1_weekly_enhanced.csv"
    df = pd.read_csv(src)
    df["week_start"] = pd.to_datetime(df["week_start"])
    df["week_end"] = pd.to_datetime(df["week_end"])
    df = df.sort_values(["plot_id", "orbit", "week_start"]).reset_index(drop=True)

    for c in ["vv_median_db", "vh_median_db", "vv_vh_ratio_median_db"]:
        grp = df.groupby(["plot_id", "orbit"])[c]
        baseline = grp.transform("median")
        mad = grp.transform(lambda x: (x - x.median()).abs().median()).replace(0, np.nan)
        df[f"{c}_delta_from_plot_median"] = df[c] - baseline
        df[f"{c}_robust_z"] = (df[c] - baseline) / (1.4826 * mad)

    # Approximate 28-day change by nearest previous observation at least 21 and at most 35 days back.
    for val, outc in [
        ("vv_median_db", "vv_28d_change_db"),
        ("vh_median_db", "vh_28d_change_db"),
        ("vv_vh_ratio_median_db", "vv_vh_ratio_28d_change_db"),
    ]:
        df[outc] = np.nan
        for (_, _), g in df.groupby(["plot_id", "orbit"], sort=False):
            g = g.sort_values("week_start")
            idx = g.index.to_numpy()
            dates = g["week_start"].to_numpy(dtype="datetime64[ns]")
            vals = g[val].to_numpy(dtype=float)
            for i, ix in enumerate(idx):
                target = dates[i] - np.timedelta64(28, "D")
                diffs = np.abs((dates[:i] - target).astype("timedelta64[D]").astype(int))
                if len(diffs) == 0:
                    continue
                j = int(np.argmin(diffs))
                if int(diffs[j]) <= 14:
                    # avoid pretending two distant acquisitions are 28d change
                    if np.isfinite(vals[i]) and np.isfinite(vals[j]):
                        df.loc[ix, outc] = vals[i] - vals[j]
        
    # Simple composite relative SAR moisture-change score, not absolute soil moisture.
    df["sar_moisture_change_score"] = (
        -df["vv_28d_change_db"] - df["vh_28d_change_db"]
    ) / 2.0
    df.to_csv(out, index=False)
    return out, df


def add_weekly_spectral_anomalies():
    src = BASE / "ndvi_ndwi_weekly_phenology.csv"
    out = BASE / "disha_weekly_spectral_anomalies.csv"
    df = pd.read_csv(src)
    df["week_start"] = pd.to_datetime(df["week_start"])
    df["month"] = df["week_start"].dt.month
    df = df.sort_values(["plot_id", "week_start"]).reset_index(drop=True)

    for c in ["ndvi_mean", "ndwi_mean"]:
        g = df.groupby(["plot_id", "month"])[c]
        df[f"{c}_historical_median"] = g.transform("median")
        df[f"{c}_robust_anomaly"] = g.transform(robust_z_grouped)
        # Percentile is more stable when historical variability is very small.
        df[f"{c}_historical_percentile"] = g.transform(lambda x: x.rank(pct=True))

    out_cols = [
        "week_start", "plot_id", "ndvi_mean", "ndvi_count", "ndwi_mean", "ndwi_count",
        "source_image_count", "ndvi_mean_historical_median", "ndvi_mean_robust_anomaly",
        "ndvi_mean_historical_percentile", "ndwi_mean_historical_median",
        "ndwi_mean_robust_anomaly", "ndwi_mean_historical_percentile"
    ]
    df[out_cols].to_csv(out, index=False)
    return out, df


def add_thermal_anomalies():
    src = BASE / "landsat_thermal_enhanced.csv"
    out = BASE / "disha_thermal_anomalies.csv"
    df = pd.read_csv(src)
    df["acquisition_date"] = pd.to_datetime(df["acquisition_date"])
    df["month"] = df["acquisition_date"].dt.month
    df = df.sort_values(["plot_id", "acquisition_date"]).reset_index(drop=True)

    for c in ["lst_median_c", "cwsi_relative", "thermal_stress_percentile", "delta_t_c", "ifs_vpd_kpa"]:
        if c not in df:
            continue
        g = df.groupby(["plot_id", "month"])[c]
        df[f"{c}_historical_median"] = g.transform("median")
        df[f"{c}_robust_anomaly"] = g.transform(robust_z_grouped)
        df[f"{c}_historical_percentile"] = g.transform(lambda x: x.rank(pct=True))

    # Multi-signal stress flag. Threshold is deliberately percentile-based, not field-calibrated.
    high = (
        (df.get("cwsi_relative_historical_percentile", pd.Series(index=df.index, dtype=float)) >= 0.80)
        & (df.get("thermal_stress_percentile_historical_percentile", pd.Series(index=df.index, dtype=float)) >= 0.80)
    )
    low_ndvi_proxy = df.get("canopy_ndvi", pd.Series(index=df.index, dtype=float))
    # Only use thermal fields here; no hard NDVI threshold is imposed.
    df["thermal_high_stress_relative_flag"] = high.astype("Int64")

    cols = [
        "plot_id", "acquisition_date", "scene_id", "sensor", "lst_median_c", "delta_t_c",
        "cwsi_relative", "thermal_stress_percentile", "ifs_vpd_kpa", "thermal_pixel_fraction",
        "lst_median_c_historical_median", "lst_median_c_robust_anomaly",
        "lst_median_c_historical_percentile", "cwsi_relative_historical_median",
        "cwsi_relative_robust_anomaly", "cwsi_relative_historical_percentile",
        "thermal_stress_percentile_historical_median", "thermal_stress_percentile_robust_anomaly",
        "thermal_stress_percentile_historical_percentile", "delta_t_c_historical_median",
        "delta_t_c_robust_anomaly", "delta_t_c_historical_percentile",
        "ifs_vpd_kpa_historical_median", "ifs_vpd_kpa_robust_anomaly",
        "ifs_vpd_kpa_historical_percentile", "thermal_high_stress_relative_flag"
    ]
    cols = [c for c in cols if c in df.columns]
    df[cols].to_csv(out, index=False)
    return out, df


def audit_thermal_coverage():
    src = BASE / "landsat_thermal_enhanced.csv"
    plots = pd.read_csv(BASE / "plots_summary.csv")
    df = pd.read_csv(src)
    df["acquisition_date"] = pd.to_datetime(df["acquisition_date"])
    agg = df.groupby("plot_id").agg(
        thermal_observation_count=("acquisition_date", "count"),
        first_observation=("acquisition_date", "min"),
        last_observation=("acquisition_date", "max"),
        median_thermal_pixel_fraction=("thermal_pixel_fraction", "median"),
        median_thermal_pixel_count=("thermal_pixel_count", "median"),
    ).reset_index()
    out = plots[["plot_id", "village", "area_ha"]].merge(agg, on="plot_id", how="left")
    out["has_landsat_thermal"] = out["thermal_observation_count"].fillna(0).gt(0)
    out["thermal_observation_count"] = out["thermal_observation_count"].fillna(0).astype(int)
    path = BASE / "disha_thermal_coverage_audit.csv"
    out.to_csv(path, index=False)
    return path, out


def main():
    outputs = []
    for fn in [add_s1_features, add_weekly_spectral_anomalies, add_thermal_anomalies, audit_thermal_coverage]:
        p, df = fn()
        outputs.append((str(p), len(df), len(df.columns)))
    print("Disha Phase 1 completed:")
    for item in outputs:
        print(item)

if __name__ == "__main__":
    main()
