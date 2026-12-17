from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict


# ============================================================
# PATHS
# ============================================================

BASE = Path(__file__).resolve().parent
PROC = BASE / "data" / "processed"

THERMAL_SAR = PROC / "disha_s1_thermal_aligned.csv"
S2 = PROC / "ndvi_ndwi_monthly.csv"
LAI = PROC / "disha_s2_lai_monthly.csv"
RED = PROC / "disha_s2_rededge_monthly.csv"
MASTER = PROC / "master_daily.csv"

OUT = PROC / "disha_feature_ablation_v3.csv"


# ============================================================
# LOAD THERMAL + SAR
# ============================================================

print("Loading thermal + aligned SAR...")

df = pd.read_csv(
    THERMAL_SAR,
    low_memory=False
)

df["thermal_date"] = pd.to_datetime(
    df["thermal_date"],
    errors="coerce"
)

df["plot_id"] = (
    df["plot_id"]
    .astype(str)
    .str.strip()
)

df["year"] = df["thermal_date"].dt.year
df["month"] = df["thermal_date"].dt.month

df["month_key"] = (
    df["year"].astype(str)
    + "-"
    + df["month"].astype(str).str.zfill(2)
)


# ============================================================
# LOAD EXISTING SENTINEL-2 NDVI/NDWI
# ============================================================

print("Loading existing Sentinel-2 NDVI/NDWI...")

s2 = pd.read_csv(
    S2,
    low_memory=False
)

s2["plot_id"] = (
    s2["plot_id"]
    .astype(str)
    .str.strip()
)

s2["month_key"] = (
    s2["year"].astype(str)
    + "-"
    + s2["month"].astype(str).str.zfill(2)
)

s2_small = s2[
    [
        "plot_id",
        "month_key",
        "ndvi_mean",
        "ndwi_mean",
        "ndvi_count",
        "ndwi_count",
    ]
].drop_duplicates(
    ["plot_id", "month_key"]
)

df = df.merge(
    s2_small,
    on=["plot_id", "month_key"],
    how="left",
    validate="many_to_one"
)


# ============================================================
# LOAD LAI
# ============================================================

print("Loading LAI...")

lai = pd.read_csv(
    LAI,
    low_memory=False
)

lai["plot_id"] = (
    lai["plot_id"]
    .astype(str)
    .str.strip()
)

lai["month_key"] = (
    lai["year"].astype(str)
    + "-"
    + lai["month"].astype(str).str.zfill(2)
)

lai_small = lai[
    [
        "plot_id",
        "month_key",
        "lai_mean",
        "lai_count",
    ]
].drop_duplicates(
    ["plot_id", "month_key"]
)

df = df.merge(
    lai_small,
    on=["plot_id", "month_key"],
    how="left",
    validate="many_to_one"
)


# ============================================================
# LOAD NDRE
# ============================================================

print("Loading Sentinel-2 red-edge...")

red = pd.read_csv(
    RED,
    low_memory=False
)

red["plot_id"] = (
    red["plot_id"]
    .astype(str)
    .str.strip()
)

red["month_key"] = (
    red["year"].astype(str)
    + "-"
    + red["month"].astype(str).str.zfill(2)
)

red_small = red[
    [
        "plot_id",
        "month_key",
        "ndre_b5_mean",
        "ndre_b6_mean",
        "ndre_b7_mean",
        "valid_20m_pixels",
    ]
].drop_duplicates(
    ["plot_id", "month_key"]
)

df = df.merge(
    red_small,
    on=["plot_id", "month_key"],
    how="left",
    validate="many_to_one"
)


# ============================================================
# LOAD DAILY DEPLETION TARGET
# ============================================================

print("Loading daily depletion target...")

master = pd.read_csv(
    MASTER,
    low_memory=False,
    usecols=[
        "plot_id",
        "date",
        "depletion_mm",
    ]
)

master["plot_id"] = (
    master["plot_id"]
    .astype(str)
    .str.strip()
)

master["date"] = pd.to_datetime(
    master["date"],
    errors="coerce"
)

master["date_key"] = (
    master["date"]
    .dt.strftime("%Y-%m-%d")
)

df["date_key"] = (
    df["thermal_date"]
    .dt.strftime("%Y-%m-%d")
)

target = master[
    [
        "plot_id",
        "date_key",
        "depletion_mm",
    ]
].drop_duplicates(
    ["plot_id", "date_key"]
)

df = df.merge(
    target,
    on=["plot_id", "date_key"],
    how="left",
    validate="many_to_one"
)


# ============================================================
# RENAME ACTUAL THERMAL V3 CWSI
# ============================================================

if "cwsi_relative" not in df.columns:

    raise RuntimeError(
        "Expected 'cwsi_relative' in thermal file "
        "but it was not found."
    )

df["cwsi_v3"] = df["cwsi_relative"]


# ============================================================
# FEATURE AVAILABILITY
# ============================================================

FEATURES_TO_CHECK = [
    "ndvi_mean",
    "ndwi_mean",
    "cwsi_v3",
    "sar_vv_recent",
    "sar_vv_change_7d",
    "sar_vv_change_28d",
    "sar_vh_change_7d",
    "sar_vh_change_28d",
    "sar_vv_robust_z",
    "lai_mean",
    "ndre_b5_mean",
    "ndre_b6_mean",
    "ndre_b7_mean",
    "depletion_mm",
]

print("\n=== FEATURE AVAILABILITY ===")

for c in FEATURES_TO_CHECK:

    if c in df.columns:

        print(
            f"{c:28s}"
            f"{int(df[c].notna().sum()):5d}"
            f" / {len(df)}"
        )

    else:

        print(
            f"{c:28s} MISSING"
        )


# ============================================================
# IMPORTANT:
# COMMON THERMAL/SAR OBSERVATION POPULATION
# ============================================================

# We require the variables that define the existing baseline
# to be available before comparing additions.

BASELINE = [
    "ndvi_mean",
    "ndwi_mean",
    "cwsi_v3",
    "sar_vv_recent",
    "sar_vv_change_7d",
    "sar_vv_robust_z",
]


baseline_available = df[
    ["plot_id", "depletion_mm"] + BASELINE
].dropna().copy()

print(
    "\nRows with complete baseline:",
    len(baseline_available)
)

print(
    "Plots with complete baseline:",
    baseline_available["plot_id"].nunique()
)


# ============================================================
# MODEL EVALUATION
# ============================================================

def evaluate(features, label):

    use = df[
        ["plot_id", "depletion_mm"] + features
    ].dropna().copy()

    if len(use) < 100:

        print(
            f"Skipping {label}: "
            f"only {len(use)} usable rows."
        )

        return None

    X = use[features]
    y = use["depletion_mm"]

    groups = use["plot_id"]

    model = ExtraTreesRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        min_samples_leaf=5,
    )

    cv = GroupKFold(
        n_splits=5
    )

    pred = cross_val_predict(
        model,
        X,
        y,
        cv=cv,
        groups=groups,
        n_jobs=1,
    )

    mae = mean_absolute_error(
        y,
        pred
    )

    rmse = np.sqrt(
        mean_squared_error(
            y,
            pred
        )
    )

    r2 = r2_score(
        y,
        pred
    )

    return {
        "experiment": label,
        "n_features": len(features),
        "n_rows": len(use),
        "n_plots": use["plot_id"].nunique(),
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "features": ", ".join(features),
    }


# ============================================================
# EXPERIMENTS
# ============================================================

experiments = [

    (
        BASELINE,
        "baseline_RS_plus_SAR"
    ),

    (
        BASELINE + ["lai_mean"],
        "baseline_plus_LAI"
    ),

    (
        BASELINE + ["ndre_b5_mean"],
        "baseline_plus_NDRE_B5"
    ),

    (
        BASELINE + ["ndre_b6_mean"],
        "baseline_plus_NDRE_B6"
    ),

    (
        BASELINE + ["ndre_b7_mean"],
        "baseline_plus_NDRE_B7"
    ),

    (
        BASELINE + [
            "lai_mean",
            "ndre_b6_mean",
        ],
        "baseline_plus_LAI_NDRE_B6"
    ),

]


# ============================================================
# RUN
# ============================================================

results = []

for features, label in experiments:

    print(
        f"\nRunning: {label}"
    )

    result = evaluate(
        features,
        label
    )

    if result is not None:

        results.append(
            result
        )


# ============================================================
# SAVE
# ============================================================

results_df = pd.DataFrame(
    results
)

if results_df.empty:

    raise RuntimeError(
        "No experiment produced enough complete rows."
    )

results_df.to_csv(
    OUT,
    index=False
)


# ============================================================
# DISPLAY
# ============================================================

print("\n=== RESULTS ===")

print(
    results_df[
        [
            "experiment",
            "n_features",
            "n_rows",
            "n_plots",
            "MAE",
            "RMSE",
            "R2",
        ]
    ].to_string(index=False)
)

best = results_df.sort_values(
    "RMSE"
).iloc[0]

print(
    "\nBest experiment:",
    best["experiment"]
)

print(
    "\nBest features:",
    best["features"]
)

print(
    "\nOutput:",
    OUT
)