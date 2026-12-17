from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict


BASE = Path(__file__).resolve().parent
PROC = BASE / "data" / "processed"

MASTER = PROC / "master_daily.csv"
S1_MONTHLY = PROC / "sentinel1_soil_moisture_monthly.csv"
LAI_FILE = PROC / "disha_s2_lai_monthly.csv"
REDEDGE_FILE = PROC / "disha_s2_rededge_monthly.csv"

OUTPUT = PROC / "disha_proxy_feature_test_v2.csv"
IMPORTANCE = PROC / "disha_proxy_feature_importance_v2.csv"


# ============================================================
# LOAD MASTER
# ============================================================

print("Loading master_daily.csv...")

df = pd.read_csv(
    MASTER,
    low_memory=False
)

df["date"] = pd.to_datetime(
    df["date"],
    errors="coerce"
)

df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month


# ============================================================
# EXISTING BASELINE
# ============================================================

BASELINE = [
    "ndvi_mean",
    "ndwi_mean",
    "cwsi_v3",
]

TARGET = "depletion_mm"


# ============================================================
# SENTINEL-1 MONTHLY
# ============================================================

print("Loading Sentinel-1 monthly proxy...")

s1 = pd.read_csv(
    S1_MONTHLY
)

s1["month_key"] = (
    s1["year"].astype(str)
    + "-"
    + s1["month"].astype(str).str.zfill(2)
)

df["month_key"] = (
    df["year"].astype(str)
    + "-"
    + df["month"].astype(str).str.zfill(2)
)

s1_small = s1[
    [
        "plot_id",
        "month_key",
        "vv_backscatter_db",
        "vv_count",
    ]
].copy()

s1_small = s1_small.drop_duplicates(
    ["plot_id", "month_key"]
)

df = df.merge(
    s1_small,
    on=["plot_id", "month_key"],
    how="left"
)

# ============================================================
# LAI
# ============================================================

print("Loading LAI...")

lai = pd.read_csv(
    LAI_FILE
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
    how="left"
)


# ============================================================
# RED-EDGE / NDRE
# ============================================================

print("Loading Sentinel-2 red-edge...")

red = pd.read_csv(
    REDEDGE_FILE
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
    how="left"
)


# ============================================================
# VERIFY CANDIDATES
# ============================================================

print("\n=== AVAILABLE FEATURES ===")

for col in [
    "ndvi_mean",
    "ndwi_mean",
    "cwsi_v3",
    "vv_backscatter_db",
    "lai_mean",
    "ndre_b5_mean",
    "ndre_b6_mean",
    "ndre_b7_mean",
]:
    print(
        f"{col:25s}",
        "present" if col in df.columns else "MISSING"
    )


# ============================================================
# USE ONLY ROWS WITH TARGET
# ============================================================

df = df.dropna(
    subset=[TARGET]
).copy()

print(
    "\nRows with depletion target:",
    len(df)
)


# ============================================================
# IMPORTANT:
# Use only observations where CWSI exists.
#
# This gives the same thermal-observation population
# for all experiments.
# ============================================================

df = df.dropna(
    subset=["cwsi_v3"]
).copy()

print(
    "Rows with CWSI:",
    len(df)
)


# ============================================================
# BASELINE NOW INCLUDES SAR
# ============================================================

BASELINE = [
    "ndvi_mean",
    "ndwi_mean",
    "cwsi_v3",
    "vv_backscatter_db",
]


# ============================================================
# CHECK BASELINE COMPLETENESS
# ============================================================

print("\nBaseline feature availability:")

for col in BASELINE:
    print(
        col,
        "non-null =",
        int(df[col].notna().sum())
    )


# ============================================================
# MODEL DATA
# ============================================================

def evaluate(features, label):

    use = df[
        [TARGET, "plot_id"] + features
    ].dropna()

    if len(use) < 100:
        print(
            f"Skipping {label}: only {len(use)} rows."
        )
        return None

    X = use[features]
    y = use[TARGET]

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
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "features": ", ".join(features),
    }


# ============================================================
# EXPERIMENTS
# ============================================================

experiments = []

# ------------------------------------------------------------
# Baseline
# ------------------------------------------------------------

experiments.append(
    (
        BASELINE,
        "baseline_existing_plus_S1"
    )
)


# ------------------------------------------------------------
# + LAI
# ------------------------------------------------------------

if "lai_mean" in df.columns:

    experiments.append(
        (
            BASELINE + ["lai_mean"],
            "baseline_plus_LAI"
        )
    )


# ------------------------------------------------------------
# + NDRE B5
# ------------------------------------------------------------

experiments.append(
    (
        BASELINE + ["ndre_b5_mean"],
        "baseline_plus_NDRE_B5"
    )
)


# ------------------------------------------------------------
# + NDRE B6
# ------------------------------------------------------------

experiments.append(
    (
        BASELINE + ["ndre_b6_mean"],
        "baseline_plus_NDRE_B6"
    )
)


# ------------------------------------------------------------
# + NDRE B7
# ------------------------------------------------------------

experiments.append(
    (
        BASELINE + ["ndre_b7_mean"],
        "baseline_plus_NDRE_B7"
    )
)


# ------------------------------------------------------------
# + all new spectral
# ------------------------------------------------------------

experiments.append(
    (
        BASELINE
        + [
            "lai_mean",
            "ndre_b5_mean",
            "ndre_b6_mean",
            "ndre_b7_mean",
        ],
        "baseline_plus_all_new_spectral"
    )
)


# ============================================================
# RUN
# ============================================================

results = []

for features, label in experiments:

    result = evaluate(
        features,
        label
    )

    if result is not None:
        results.append(result)


results_df = pd.DataFrame(
    results
)


# ============================================================
# SAVE
# ============================================================

results_df.to_csv(
    OUTPUT,
    index=False
)


# ============================================================
# BEST MODEL IMPORTANCE
# ============================================================

if len(results_df) > 0:

    best = results_df.sort_values(
        "RMSE"
    ).iloc[0]

    best_features = (
        best["features"].split(", ")
    )

    use = df[
        [TARGET, "plot_id"] + best_features
    ].dropna()

    X = use[best_features]
    y = use[TARGET]

    model = ExtraTreesRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        min_samples_leaf=5,
    )

    model.fit(
        X,
        y
    )

    importance = pd.DataFrame(
        {
            "feature": best_features,
            "importance": model.feature_importances_,
        }
    ).sort_values(
        "importance",
        ascending=False
    )

    importance.to_csv(
        IMPORTANCE,
        index=False
    )


# ============================================================
# PRINT
# ============================================================

print("\n=== RESULTS ===")

print(
    results_df[
        [
            "experiment",
            "n_features",
            "n_rows",
            "MAE",
            "RMSE",
            "R2",
        ]
    ].to_string(index=False)
)

if len(results_df) > 0:

    print(
        "\nBest experiment:",
        results_df.sort_values("RMSE")
        .iloc[0]["experiment"]
    )

print("\nWrote:")
print(OUTPUT)
print(IMPORTANCE)