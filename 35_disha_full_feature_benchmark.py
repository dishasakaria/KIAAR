from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    RandomForestRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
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

RESULTS_OUT = PROC / "disha_full_feature_benchmark.csv"
PRED_OUT = PROC / "disha_full_feature_benchmark_predictions.csv"


# ============================================================
# LOAD FEATURE UNIVERSE
# ============================================================

print("Loading Disha feature universe...")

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

print(
    "Feature rows:",
    len(df)
)

print(
    "Feature plots:",
    df["plot_id"].nunique()
)


# ============================================================
# BUILD TARGET FROM MASTER
# ============================================================

print("\nLoading depletion target...")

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


# ------------------------------------------------------------
# One target per plot-date
# ------------------------------------------------------------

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


print(
    "Matched target rows:",
    df["depletion_mm"].notna().sum()
)


# ============================================================
# CANDIDATE FEATURE GROUPS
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

    "crop_state": [
        "state_growth_stage_code",
        "state_gdd_accumulated",
        "state_days_since_cycle_onset",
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


# ============================================================
# KEEP ONLY ACTUAL COLUMNS
# ============================================================

for group in FEATURE_GROUPS:

    FEATURE_GROUPS[group] = [
        c for c in FEATURE_GROUPS[group]
        if c in df.columns
    ]


print("\n=== FEATURE GROUPS ===")

for group, cols in FEATURE_GROUPS.items():

    print(
        f"{group:25s}: {len(cols)}"
    )


# ============================================================
# FULL FEATURE SET
# ============================================================

ALL_FEATURES = []

for cols in FEATURE_GROUPS.values():

    ALL_FEATURES.extend(
        cols
    )

ALL_FEATURES = list(
    dict.fromkeys(
        ALL_FEATURES
    )
)

print(
    "\nAll candidate features:",
    len(ALL_FEATURES)
)


# ============================================================
# DROP TARGET-MISSING ROWS
# ============================================================

df = df.dropna(
    subset=[
        "depletion_mm"
    ]
).copy()

print(
    "Rows with target:",
    len(df)
)

print(
    "Plots with target:",
    df["plot_id"].nunique()
)


# ============================================================
# GROUP CONFIGURATIONS
# ============================================================

GROUP_CONFIGS = {

    "optical_only": [
        "optical"
    ],

    "thermal_only": [
        "thermal"
    ],

    "sar_only": [
        "sar"
    ],

    "weather_only": [
        "weather_3d",
        "weather_7d",
        "weather_14d",
        "weather_30d",
        "weather_persistence",
    ],

    "crop_state_only": [
        "crop_state"
    ],

    "optical_thermal": [
        "optical",
        "thermal",
    ],

    "optical_thermal_sar": [
        "optical",
        "thermal",
        "sar",
    ],

    "optical_thermal_sar_weather": [
        "optical",
        "thermal",
        "sar",
        "weather_3d",
        "weather_7d",
        "weather_14d",
        "weather_30d",
        "weather_persistence",
    ],

    "all_groups": [
        "optical",
        "thermal",
        "sar",
        "crop_state",
        "weather_3d",
        "weather_7d",
        "weather_14d",
        "weather_30d",
        "weather_persistence",
    ],
}


def features_for_groups(groups):

    features = []

    for group in groups:

        features.extend(
            FEATURE_GROUPS[group]
        )

    return list(
        dict.fromkeys(
            features
        )
    )


# ============================================================
# MODELS
# ============================================================

def build_model(model):

    # Median imputation + missingness indicators are fitted
    # independently inside every training fold.
    #
    # Tree models do not require scaling.

    return Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    add_indicator=True
                )
            ),
            (
                "model",
                model
            ),
        ]
    )


MODELS = {

    "ExtraTrees": build_model(
        ExtraTreesRegressor(
            n_estimators=500,
            min_samples_leaf=5,
            max_features=0.8,
            random_state=42,
            n_jobs=-1,
        )
    ),

    "RandomForest": build_model(
        RandomForestRegressor(
            n_estimators=500,
            min_samples_leaf=5,
            max_features=0.8,
            random_state=42,
            n_jobs=-1,
        )
    ),

    "HistGradientBoosting": build_model(
        HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            random_state=42,
            early_stopping=False,
        )
    ),
}


# ============================================================
# CROSS-VALIDATION
# ============================================================

cv = GroupKFold(
    n_splits=5
)


def evaluate_model(
    X,
    y,
    groups,
    model
):

    predictions = np.full(
        len(y),
        np.nan
    )

    for fold, (
        train_idx,
        test_idx
    ) in enumerate(
        cv.split(
            X,
            y,
            groups=groups
        ),
        start=1
    ):

        X_train = X.iloc[
            train_idx
        ]

        X_test = X.iloc[
            test_idx
        ]

        y_train = y.iloc[
            train_idx
        ]

        model.fit(
            X_train,
            y_train
        )

        predictions[
            test_idx
        ] = model.predict(
            X_test
        )

    return predictions


# ============================================================
# DUMMY BASELINE
# ============================================================

y = df[
    "depletion_mm"
]

groups = df[
    "plot_id"
]

dummy_predictions = np.zeros(
    len(df)
)

for train_idx, test_idx in cv.split(
    df,
    y,
    groups=groups
):

    dummy = DummyRegressor(
        strategy="mean"
    )

    dummy.fit(
        np.zeros(
            (len(train_idx), 1)
        ),
        y.iloc[
            train_idx
        ]
    )

    dummy_predictions[
        test_idx
    ] = dummy.predict(
        np.zeros(
            (len(test_idx), 1
        ))
    )


baseline_mae = mean_absolute_error(
    y,
    dummy_predictions
)

baseline_rmse = np.sqrt(
    mean_squared_error(
        y,
        dummy_predictions
    )
)

baseline_r2 = r2_score(
    y,
    dummy_predictions
)


results = [
    {
        "model": "DummyMean",
        "feature_set": "dummy",
        "n_features": 0,
        "n_rows": len(df),
        "n_plots": df["plot_id"].nunique(),
        "MAE": baseline_mae,
        "RMSE": baseline_rmse,
        "R2": baseline_r2,
    }
]


# ============================================================
# RUN FEATURE-SET / MODEL COMBINATIONS
# ============================================================

prediction_rows = []


for feature_set_name, groups_in_set in GROUP_CONFIGS.items():

    features = features_for_groups(
        groups_in_set
    )

    print(
        f"\n=== {feature_set_name} ==="
    )

    print(
        "Features:",
        len(features)
    )

    if len(features) == 0:
        continue

    X = df[
        features
    ]

    # --------------------------------------------------------
    # Record missingness before modelling
    # --------------------------------------------------------

    for model_name, model in MODELS.items():

        print(
            f"  Running {model_name}..."
        )

        pred = evaluate_model(
            X,
            y,
            groups,
            model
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

        results.append(
            {
                "model": model_name,
                "feature_set": feature_set_name,
                "n_features": len(features),
                "n_rows": len(df),
                "n_plots": df["plot_id"].nunique(),
                "MAE": mae,
                "RMSE": rmse,
                "R2": r2,
            }
        )

        for i in range(
            len(df)
        ):

            prediction_rows.append(
                {
                    "plot_id":
                        df.iloc[i]["plot_id"],

                    "thermal_date":
                        df.iloc[i]["thermal_date"],

                    "feature_set":
                        feature_set_name,

                    "model":
                        model_name,

                    "observed_depletion_mm":
                        y.iloc[i],

                    "predicted_depletion_mm":
                        pred[i],
                }
            )


# ============================================================
# SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(
    results
)

results_df = results_df.sort_values(
    "RMSE"
).reset_index(
    drop=True
)

results_df.to_csv(
    RESULTS_OUT,
    index=False
)

predictions_df = pd.DataFrame(
    prediction_rows
)

predictions_df.to_csv(
    PRED_OUT,
    index=False
)


# ============================================================
# REPORT
# ============================================================

print(
    "\n=============================================="
)

print(
    "FULL FEATURE BENCHMARK"
)

print(
    "=============================================="
)

print(
    results_df[
        [
            "model",
            "feature_set",
            "n_features",
            "n_rows",
            "n_plots",
            "MAE",
            "RMSE",
            "R2",
        ]
    ]
    .to_string(index=False)
)

print(
    "\n=== BEST MODELS ==="
)

for model_name in results_df[
    "model"
].drop_duplicates():

    subset = results_df[
        results_df["model"] == model_name
    ]

    best = subset.iloc[
        subset["RMSE"].argmin()
    ]

    print(
        f"\n{model_name}:"
    )

    print(
        "  Feature set:",
        best["feature_set"]
    )

    print(
        "  RMSE:",
        best["RMSE"]
    )

    print(
        "  MAE:",
        best["MAE"]
    )

    print(
        "  R2:",
        best["R2"]
    )


best_overall = results_df.iloc[0]

print(
    "\n=== BEST OVERALL ==="
)

print(
    best_overall.to_string()
)

print(
    "\nResults:",
    RESULTS_OUT
)

print(
    "Predictions:",
    PRED_OUT
)