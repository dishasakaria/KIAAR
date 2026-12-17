from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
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

RESULTS_OUT = PROC / "disha_nested_rf_results.csv"
FOLD_OUT = PROC / "disha_nested_rf_folds.csv"


# ============================================================
# LOAD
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
    validate="many_to_one",
)

df = df.dropna(
    subset=["depletion_mm"]
).copy()


# ============================================================
# FEATURE GROUPS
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
# OUTER / INNER CV
# ============================================================

outer_cv = GroupKFold(
    n_splits=5
)

inner_cv = GroupKFold(
    n_splits=4
)


# ============================================================
# HYPERPARAMETER GRID
# ============================================================

parameter_sets = [

    {
        "n_estimators": 300,
        "max_features": 0.4,
        "min_samples_leaf": 1,
        "min_samples_split": 2,
        "max_depth": None,
    },

    {
        "n_estimators": 500,
        "max_features": 0.5,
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
        "max_features": 0.5,
        "min_samples_leaf": 5,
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
        "n_estimators": 700,
        "max_features": 0.5,
        "min_samples_leaf": 2,
        "min_samples_split": 2,
        "max_depth": None,
    },

    {
        "n_estimators": 500,
        "max_features": 0.5,
        "min_samples_leaf": 2,
        "min_samples_split": 5,
        "max_depth": None,
    },

    {
        "n_estimators": 500,
        "max_features": 0.5,
        "min_samples_leaf": 2,
        "min_samples_split": 10,
        "max_depth": None,
    },

    {
        "n_estimators": 500,
        "max_features": 0.5,
        "min_samples_leaf": 2,
        "min_samples_split": 2,
        "max_depth": 15,
    },

    {
        "n_estimators": 500,
        "max_features": 0.5,
        "min_samples_leaf": 2,
        "min_samples_split": 2,
        "max_depth": 25,
    },
]


# ============================================================
# MODEL FACTORY
# ============================================================

def build_model(params):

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
                "rf",
                RandomForestRegressor(
                    **params,
                    random_state=42,
                    n_jobs=-1,
                )
            ),
        ]
    )


# ============================================================
# METRICS
# ============================================================

def metrics(
    y_true,
    y_pred
):

    return {
        "MAE":
            mean_absolute_error(
                y_true,
                y_pred
            ),

        "RMSE":
            np.sqrt(
                mean_squared_error(
                    y_true,
                    y_pred
                )
            ),

        "R2":
            r2_score(
                y_true,
                y_pred
            ),
    }


# ============================================================
# OUTER NESTED CV
# ============================================================

fold_results = []

all_predictions = []

for outer_fold, (
    outer_train_idx,
    outer_test_idx
) in enumerate(
    outer_cv.split(
        X,
        y,
        groups=groups
    ),
    start=1
):

    print(
        f"\n===================================="
    )

    print(
        f"OUTER FOLD {outer_fold}/5"
    )

    print(
        f"Training rows: {len(outer_train_idx)}"
    )

    print(
        f"Testing rows: {len(outer_test_idx)}"
    )

    print(
        "Training plots:",
        groups.iloc[
            outer_train_idx
        ].nunique()
    )

    print(
        "Testing plots:",
        groups.iloc[
            outer_test_idx
        ].nunique()
    )


    # --------------------------------------------------------
    # INNER TUNING
    # --------------------------------------------------------

    inner_results = []

    X_outer_train = X.iloc[
        outer_train_idx
    ]

    y_outer_train = y.iloc[
        outer_train_idx
    ]

    groups_outer_train = groups.iloc[
        outer_train_idx
    ]


    for config_id, params in enumerate(
        parameter_sets,
        start=1
    ):

        inner_predictions = np.full(
            len(outer_train_idx),
            np.nan
        )

        for (
            inner_train_rel,
            inner_valid_rel
        ) in inner_cv.split(
            X_outer_train,
            y_outer_train,
            groups=groups_outer_train
        ):

            model = build_model(
                params
            )

            model.fit(
                X_outer_train.iloc[
                    inner_train_rel
                ],
                y_outer_train.iloc[
                    inner_train_rel
                ]
            )

            inner_predictions[
                inner_valid_rel
            ] = model.predict(
                X_outer_train.iloc[
                    inner_valid_rel
                ]
            )


        inner_metric = metrics(
            y_outer_train,
            inner_predictions
        )

        inner_results.append(
            {
                "config_id":
                    config_id,

                **params,

                "inner_MAE":
                    inner_metric["MAE"],

                "inner_RMSE":
                    inner_metric["RMSE"],

                "inner_R2":
                    inner_metric["R2"],
            }
        )


    inner_results_df = pd.DataFrame(
        inner_results
    ).sort_values(
        "inner_RMSE"
    )

    best = (
        inner_results_df
        .iloc[0]
    )

    best_params = {
        "n_estimators":
            int(best["n_estimators"]),

        "max_features":
            float(best["max_features"]),

        "min_samples_leaf":
            int(best["min_samples_leaf"]),

        "min_samples_split":
            int(best["min_samples_split"]),

        "max_depth":
            None
            if pd.isna(best["max_depth"])
            else int(best["max_depth"]),
    }

    print(
        "\nSelected parameters:"
    )

    print(
        best_params
    )

    print(
        "Inner RMSE:",
        best["inner_RMSE"]
    )


    # --------------------------------------------------------
    # FINAL FIT ON OUTER TRAINING SET
    # --------------------------------------------------------

    final_model = build_model(
        best_params
    )

    final_model.fit(
        X_outer_train,
        y_outer_train
    )


    # --------------------------------------------------------
    # TRAIN PERFORMANCE
    # --------------------------------------------------------

    train_pred = final_model.predict(
        X_outer_train
    )

    train_metric = metrics(
        y_outer_train,
        train_pred
    )


    # --------------------------------------------------------
    # OUTER TEST PERFORMANCE
    # --------------------------------------------------------

    X_outer_test = X.iloc[
        outer_test_idx
    ]

    y_outer_test = y.iloc[
        outer_test_idx
    ]

    test_pred = final_model.predict(
        X_outer_test
    )

    test_metric = metrics(
        y_outer_test,
        test_pred
    )


    print(
        "\nTrain:"
    )

    print(train_metric)

    print(
        "Outer test:"
    )

    print(test_metric)


    # --------------------------------------------------------
    # GENERALIZATION GAP
    # --------------------------------------------------------

    rmse_gap = (
        test_metric["RMSE"]
        - train_metric["RMSE"]
    )

    r2_gap = (
        train_metric["R2"]
        - test_metric["R2"]
    )


    fold_results.append(
        {
            "outer_fold":
                outer_fold,

            "train_rows":
                len(outer_train_idx),

            "test_rows":
                len(outer_test_idx),

            "train_plots":
                groups.iloc[
                    outer_train_idx
                ].nunique(),

            "test_plots":
                groups.iloc[
                    outer_test_idx
                ].nunique(),

            "train_MAE":
                train_metric["MAE"],

            "train_RMSE":
                train_metric["RMSE"],

            "train_R2":
                train_metric["R2"],

            "test_MAE":
                test_metric["MAE"],

            "test_RMSE":
                test_metric["RMSE"],

            "test_R2":
                test_metric["R2"],

            "RMSE_generalization_gap":
                rmse_gap,

            "R2_generalization_gap":
                r2_gap,

            **{
                f"best_{k}":
                    v
                for k, v
                in best_params.items()
            },
        }
    )


    # --------------------------------------------------------
    # STORE OUTER PREDICTIONS
    # --------------------------------------------------------

    for idx, pred in zip(
        outer_test_idx,
        test_pred
    ):

        all_predictions.append(
            {
                "plot_id":
                    df.iloc[idx]["plot_id"],

                "thermal_date":
                    df.iloc[idx]["thermal_date"],

                "observed_depletion_mm":
                    y.iloc[idx],

                "predicted_depletion_mm":
                    pred,

                "outer_fold":
                    outer_fold,
            }
        )


# ============================================================
# RESULTS
# ============================================================

fold_df = pd.DataFrame(
    fold_results
)

prediction_df = pd.DataFrame(
    all_predictions
)


# ============================================================
# OVERALL OUTER PERFORMANCE
# ============================================================

overall_metrics = metrics(
    prediction_df[
        "observed_depletion_mm"
    ],

    prediction_df[
        "predicted_depletion_mm"
    ]
)


print(
    "\n========================================"
)

print(
    "NESTED CROSS-VALIDATION RESULT"
)

print(
    "========================================"
)

print(
    "\nOuter-fold results:"
)

print(
    fold_df[
        [
            "outer_fold",
            "train_RMSE",
            "test_RMSE",
            "train_R2",
            "test_R2",
            "RMSE_generalization_gap",
            "R2_generalization_gap",
        ]
    ]
    .to_string(index=False)
)


print(
    "\nOverall outer test:"
)

print(
    overall_metrics
)


print(
    "\nMean outer-test RMSE:",
    fold_df["test_RMSE"].mean()
)

print(
    "Std outer-test RMSE:",
    fold_df["test_RMSE"].std()
)

print(
    "Mean outer-test R2:",
    fold_df["test_R2"].mean()
)

print(
    "Std outer-test R2:",
    fold_df["test_R2"].std()
)

print(
    "\nMean RMSE generalization gap:",
    fold_df[
        "RMSE_generalization_gap"
    ].mean()
)

print(
    "Mean R2 generalization gap:",
    fold_df[
        "R2_generalization_gap"
    ].mean()
)


# ============================================================
# SAVE
# ============================================================

fold_df.to_csv(
    FOLD_OUT,
    index=False
)

prediction_df.to_csv(
    RESULTS_OUT,
    index=False
)

print(
    "\nFold results:",
    FOLD_OUT
)

print(
    "Predictions:",
    RESULTS_OUT
)