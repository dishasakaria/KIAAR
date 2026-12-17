from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline


# ============================================================
# PATHS
# ============================================================

BASE = Path(__file__).resolve().parent
PROC = BASE / "data" / "processed"

FEATURES = PROC / "disha_feature_universe.csv"
MASTER = PROC / "master_daily.csv"

RESULTS_OUT = PROC / "disha_rf_optimization.csv"
IMPORTANCE_OUT = PROC / "disha_rf_permutation_importance.csv"


# ============================================================
# LOAD FEATURE UNIVERSE
# ============================================================

print("Loading feature universe...")

df = pd.read_csv(
    FEATURES,
    low_memory=False
)

df["plot_id"] = (
    df["plot_id"]
    .astype(str)
    .str.strip()
)

df["thermal_date"] = pd.to_datetime(
    df["thermal_date"],
    errors="coerce"
)

df["date_key"] = (
    df["thermal_date"]
    .dt.strftime("%Y-%m-%d")
)


# ============================================================
# TARGET
# ============================================================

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

target = (
    master[
        [
            "plot_id",
            "date_key",
            "depletion_mm",
        ]
    ]
    .drop_duplicates(
        ["plot_id", "date_key"]
    )
)

df = df.merge(
    target,
    on=[
        "plot_id",
        "date_key",
    ],
    how="left",
    validate="many_to_one"
)

df = df.dropna(
    subset=["depletion_mm"]
).copy()


# ============================================================
# FEATURE SET
# ============================================================

FEATURE_GROUPS = {

    "optical": [
        "s2_ndvi",
        "s2_ndwi",
        "s2_ndre_b5",
        "s2_ndre_b6",
        "s2_ndre_b7",
        "s2_evi",
        "s2_lai",
    ],

    "thermal": [
        "lst_mean_c",
        "lst_uncertainty_mean_c",
        "delta_t_c",
        "cwsi_raw",
        "cwsi_relative",
        "thermal_stress_percentile",
        "thermal_quality_weight",
        "vpd_kpa",
    ],

    "sar": [
        "sar_vv_recent",
        "sar_vh_recent",
        "sar_vv_vh_ratio_recent",
        "sar_vv_robust_z",
        "sar_vv_change_7d_actual",
        "sar_vv_change_28d_actual",
        "sar_vh_change_7d_actual",
        "sar_vh_change_28d_actual",
        "days_since_sar",
    ],

    "weather_3d": [
        "precip_sum_3d",
        "precip_days_3d",
        "et0_sum_3d",
        "vpd_mean_3d",
        "vpd_max_3d",
        "vpd_high_days_3d",
        "heat_days_3d",
        "precip_minus_et0_3d",
        "et0_minus_precip_3d",
    ],

    "weather_7d": [
        "precip_sum_7d",
        "precip_days_7d",
        "et0_sum_7d",
        "vpd_mean_7d",
        "vpd_max_7d",
        "vpd_high_days_7d",
        "heat_days_7d",
        "precip_minus_et0_7d",
        "et0_minus_precip_7d",
    ],

    "weather_14d": [
        "precip_sum_14d",
        "precip_days_14d",
        "et0_sum_14d",
        "vpd_mean_14d",
        "vpd_max_14d",
        "vpd_high_days_14d",
        "heat_days_14d",
        "precip_minus_et0_14d",
        "et0_minus_precip_14d",
    ],

    "weather_30d": [
        "precip_sum_30d",
        "precip_days_30d",
        "et0_sum_30d",
        "vpd_mean_30d",
        "vpd_max_30d",
        "vpd_high_days_30d",
        "heat_days_30d",
        "precip_minus_et0_30d",
        "et0_minus_precip_30d",
    ],

    "weather_persistence": [
        "days_since_last_rain_daily",
        "consecutive_dry_days_daily",
    ],
}


ALL_FEATURES = []

for cols in FEATURE_GROUPS.values():

    ALL_FEATURES.extend(
        [
            c for c in cols
            if c in df.columns
        ]
    )

ALL_FEATURES = list(
    dict.fromkeys(
        ALL_FEATURES
    )
)


print(
    "\nCandidate features:",
    len(ALL_FEATURES)
)


# ============================================================
# DATA
# ============================================================

X = df[
    ALL_FEATURES
].copy()

y = df[
    "depletion_mm"
].copy()

groups = df[
    "plot_id"
].copy()


# ============================================================
# FIXED GROUPED FOLDS
# ============================================================

cv = GroupKFold(
    n_splits=5
)

folds = list(
    cv.split(
        X,
        y,
        groups=groups
    )
)


# ============================================================
# EVALUATION
# ============================================================

def evaluate(params):

    model = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    add_indicator=True
                )
            ),

            (
                "rf",
                RandomForestRegressor(
                    n_estimators=params[
                        "n_estimators"
                    ],

                    max_features=params[
                        "max_features"
                    ],

                    min_samples_leaf=params[
                        "min_samples_leaf"
                    ],

                    min_samples_split=params[
                        "min_samples_split"
                    ],

                    max_depth=params[
                        "max_depth"
                    ],

                    random_state=42,
                    n_jobs=-1,
                )
            ),
        ]
    )

    predictions = np.full(
        len(y),
        np.nan
    )

    for train_idx, test_idx in folds:

        model.fit(
            X.iloc[train_idx],
            y.iloc[train_idx]
        )

        predictions[test_idx] = (
            model.predict(
                X.iloc[test_idx]
            )
        )

    mae = mean_absolute_error(
        y,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y,
            predictions
        )
    )

    r2 = r2_score(
        y,
        predictions
    )

    return (
        mae,
        rmse,
        r2,
    )


# ============================================================
# SEARCH SPACE
# ============================================================

parameter_sets = [

    {
        "n_estimators": 500,
        "max_features": 0.5,
        "min_samples_leaf": 1,
        "min_samples_split": 2,
        "max_depth": None,
    },

    {
        "n_estimators": 500,
        "max_features": 0.7,
        "min_samples_leaf": 1,
        "min_samples_split": 2,
        "max_depth": None,
    },

    {
        "n_estimators": 500,
        "max_features": 1.0,
        "min_samples_leaf": 1,
        "min_samples_split": 2,
        "max_depth": None,
    },

    {
        "n_estimators": 500,
        "max_features": 0.5,
        "min_samples_leaf": 2,
        "min_samples_split": 2,
        "max_depth": None,
    },

    {
        "n_estimators": 500,
        "max_features": 0.7,
        "min_samples_leaf": 2,
        "min_samples_split": 2,
        "max_depth": None,
    },

    {
        "n_estimators": 500,
        "max_features": 0.8,
        "min_samples_leaf": 2,
        "min_samples_split": 2,
        "max_depth": None,
    },

    {
        "n_estimators": 500,
        "max_features": 0.7,
        "min_samples_leaf": 5,
        "min_samples_split": 2,
        "max_depth": None,
    },

    {
        "n_estimators": 500,
        "max_features": 0.8,
        "min_samples_leaf": 5,
        "min_samples_split": 2,
        "max_depth": None,
    },

    {
        "n_estimators": 500,
        "max_features": 0.8,
        "min_samples_leaf": 10,
        "min_samples_split": 2,
        "max_depth": None,
    },

    {
        "n_estimators": 500,
        "max_features": 0.8,
        "min_samples_leaf": 5,
        "min_samples_split": 5,
        "max_depth": None,
    },

    {
        "n_estimators": 500,
        "max_features": 0.8,
        "min_samples_leaf": 5,
        "min_samples_split": 10,
        "max_depth": None,
    },

    {
        "n_estimators": 500,
        "max_features": 0.8,
        "min_samples_leaf": 5,
        "min_samples_split": 2,
        "max_depth": 10,
    },

    {
        "n_estimators": 500,
        "max_features": 0.8,
        "min_samples_leaf": 5,
        "min_samples_split": 2,
        "max_depth": 20,
    },

    {
        "n_estimators": 1000,
        "max_features": 0.8,
        "min_samples_leaf": 5,
        "min_samples_split": 2,
        "max_depth": None,
    },
]


# ============================================================
# RUN SEARCH
# ============================================================

results = []

for i, params in enumerate(
    parameter_sets,
    start=1
):

    print(
        f"\nConfiguration "
        f"{i}/{len(parameter_sets)}"
    )

    print(params)

    mae, rmse, r2 = evaluate(
        params
    )

    result = {
        **params,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
    }

    results.append(
        result
    )

    print(
        f"MAE={mae:.4f} "
        f"RMSE={rmse:.4f} "
        f"R2={r2:.4f}"
    )


results_df = pd.DataFrame(
    results
)

results_df = results_df.sort_values(
    "RMSE"
).reset_index(
    drop=True
)


# ============================================================
# SAVE
# ============================================================

results_df.to_csv(
    RESULTS_OUT,
    index=False
)


# ============================================================
# BEST MODEL
# ============================================================

best = results_df.iloc[0]

print(
    "\n========================================"
)

print(
    "BEST RANDOM FOREST"
)

print(
    "========================================"
)

print(
    best.to_string()
)


# ============================================================
# PERMUTATION IMPORTANCE
# ============================================================

best_params = {
    key: best[key]
    for key in [
        "n_estimators",
        "max_features",
        "min_samples_leaf",
        "min_samples_split",
        "max_depth",
    ]
}


# pandas converts None/NaN in max_depth;
# restore None for the unrestricted model.
if pd.isna(
    best_params["max_depth"]
):
    best_params["max_depth"] = None
else:
    best_params["max_depth"] = int(
        best_params["max_depth"]
    )

best_params["n_estimators"] = int(
    best_params["n_estimators"]
)

best_params["min_samples_leaf"] = int(
    best_params["min_samples_leaf"]
)

best_params["min_samples_split"] = int(
    best_params["min_samples_split"]
)


best_model = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                add_indicator=True
            )
        ),
        (
            "rf",
            RandomForestRegressor(
                **best_params,
                random_state=42,
                n_jobs=-1
            )
        ),
    ]
)


# Out-of-fold predictions and permutation scores.
importance_rows = []

for fold, (
    train_idx,
    test_idx
) in enumerate(
    folds,
    start=1
):

    best_model.fit(
        X.iloc[train_idx],
        y.iloc[train_idx]
    )

    X_test = X.iloc[test_idx]
    y_test = y.iloc[test_idx]

    # Pipeline permutation importance is calculated
    # on the raw feature table. The pipeline handles
    # imputation during scoring.
    perm = permutation_importance(
        best_model,
        X_test,
        y_test,
        scoring="neg_root_mean_squared_error",
        n_repeats=10,
        random_state=42 + fold,
        n_jobs=-1,
    )

    for feature, mean_imp, std_imp in zip(
        ALL_FEATURES,
        perm.importances_mean,
        perm.importances_std,
    ):

        importance_rows.append(
            {
                "fold": fold,
                "feature": feature,
                "importance_mean": mean_imp,
                "importance_std": std_imp,
            }
        )


importance_df = pd.DataFrame(
    importance_rows
)

importance_summary = (
    importance_df
    .groupby("feature")
    .agg(
        importance_mean=(
            "importance_mean",
            "mean"
        ),
        importance_std=(
            "importance_mean",
            "std"
        ),
        fold_positive_fraction=(
            "importance_mean",
            lambda x:
                (x > 0).mean()
        ),
    )
    .reset_index()
    .sort_values(
        "importance_mean",
        ascending=False
    )
)

importance_summary.to_csv(
    IMPORTANCE_OUT,
    index=False
)


print(
    "\n=== TOP PERMUTATION FEATURES ==="
)

print(
    importance_summary
    .head(30)
    .to_string(index=False)
)


print(
    "\nResults:",
    RESULTS_OUT
)

print(
    "Importance:",
    IMPORTANCE_OUT
)