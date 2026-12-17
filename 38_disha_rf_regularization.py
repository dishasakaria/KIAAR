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

FOLD_OUT = PROC / "disha_rf_regularization_folds.csv"
PRED_OUT = PROC / "disha_rf_regularization_predictions.csv"
CONFIG_OUT = PROC / "disha_rf_regularization_configs.csv"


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
# LOAD TARGET
# ============================================================

print("Loading depletion target...")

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
# ALL 62 CANDIDATE FEATURES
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
# SAME OUTER GROUPS AS PREVIOUS EXPERIMENT
# ============================================================

outer_cv = GroupKFold(
    n_splits=5
)

inner_cv = GroupKFold(
    n_splits=4
)


outer_folds = list(
    outer_cv.split(
        X,
        y,
        groups=groups
    )
)


# ============================================================
# TARGETED REGULARIZATION GRID
# ============================================================

# We deliberately search around the previously observed
# useful region instead of doing a huge brute-force grid.

parameter_sets = [

    # More flexible
    {
        "n_estimators": 300,
        "max_features": 0.5,
        "min_samples_leaf": 1,
        "min_samples_split": 2,
        "max_depth": None,
    },

    {
        "n_estimators": 300,
        "max_features": 0.5,
        "min_samples_leaf": 2,
        "min_samples_split": 2,
        "max_depth": None,
    },

    {
        "n_estimators": 300,
        "max_features": 0.5,
        "min_samples_leaf": 3,
        "min_samples_split": 2,
        "max_depth": None,
    },

    {
        "n_estimators": 300,
        "max_features": 0.5,
        "min_samples_leaf": 5,
        "min_samples_split": 2,
        "max_depth": None,
    },

    {
        "n_estimators": 300,
        "max_features": 0.5,
        "min_samples_leaf": 8,
        "min_samples_split": 2,
        "max_depth": None,
    },

    {
        "n_estimators": 300,
        "max_features": 0.5,
        "min_samples_leaf": 10,
        "min_samples_split": 2,
        "max_depth": None,
    },

    {
        "n_estimators": 300,
        "max_features": 0.5,
        "min_samples_leaf": 15,
        "min_samples_split": 2,
        "max_depth": None,
    },

    {
        "n_estimators": 300,
        "max_features": 0.5,
        "min_samples_leaf": 20,
        "min_samples_split": 2,
        "max_depth": None,
    },

    # Feature sampling sensitivity
    {
        "n_estimators": 300,
        "max_features": 0.3,
        "min_samples_leaf": 5,
        "min_samples_split": 2,
        "max_depth": None,
    },

    {
        "n_estimators": 300,
        "max_features": 0.7,
        "min_samples_leaf": 5,
        "min_samples_split": 2,
        "max_depth": None,
    },

    # Depth regularization
    {
        "n_estimators": 300,
        "max_features": 0.5,
        "min_samples_leaf": 5,
        "min_samples_split": 2,
        "max_depth": 10,
    },

    {
        "n_estimators": 300,
        "max_features": 0.5,
        "min_samples_leaf": 5,
        "min_samples_split": 2,
        "max_depth": 15,
    },

    {
        "n_estimators": 300,
        "max_features": 0.5,
        "min_samples_leaf": 5,
        "min_samples_split": 2,
        "max_depth": 20,
    },

    # Slightly stronger split regularization
    {
        "n_estimators": 300,
        "max_features": 0.5,
        "min_samples_leaf": 5,
        "min_samples_split": 5,
        "max_depth": None,
    },

    {
        "n_estimators": 300,
        "max_features": 0.5,
        "min_samples_leaf": 5,
        "min_samples_split": 10,
        "max_depth": None,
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

def calculate_metrics(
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
# NESTED REGULARIZATION
# ============================================================

fold_rows = []
prediction_rows = []
config_rows = []


for outer_fold, (
    outer_train_idx,
    outer_test_idx
) in enumerate(
    outer_folds,
    start=1
):

    print(
        "\n========================================"
    )

    print(
        f"OUTER FOLD {outer_fold}/5"
    )

    print(
        "Training rows:",
        len(outer_train_idx)
    )

    print(
        "Testing rows:",
        len(outer_test_idx)
    )

    X_train_outer = X.iloc[
        outer_train_idx
    ]

    y_train_outer = y.iloc[
        outer_train_idx
    ]

    groups_train_outer = groups.iloc[
        outer_train_idx
    ]

    X_test_outer = X.iloc[
        outer_test_idx
    ]

    y_test_outer = y.iloc[
        outer_test_idx
    ]


    # --------------------------------------------------------
    # INNER SEARCH
    # --------------------------------------------------------

    inner_scores = []

    for config_id, params in enumerate(
        parameter_sets,
        start=1
    ):

        inner_predictions = np.full(
            len(outer_train_idx),
            np.nan
        )

        inner_folds = list(
            inner_cv.split(
                X_train_outer,
                y_train_outer,
                groups=groups_train_outer
            )
        )

        for (
            inner_train_idx,
            inner_valid_idx
        ) in inner_folds:

            model = build_model(
                params
            )

            model.fit(
                X_train_outer.iloc[
                    inner_train_idx
                ],
                y_train_outer.iloc[
                    inner_train_idx
                ]
            )

            inner_predictions[
                inner_valid_idx
            ] = model.predict(
                X_train_outer.iloc[
                    inner_valid_idx
                ]
            )


        inner_metric = calculate_metrics(
            y_train_outer,
            inner_predictions
        )

        inner_scores.append(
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


    inner_df = pd.DataFrame(
        inner_scores
    )

    inner_df = inner_df.sort_values(
        "inner_RMSE"
    ).reset_index(
        drop=True
    )

    best = inner_df.iloc[0]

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
        "\nSelected:",
        best_params
    )

    print(
        "Inner RMSE:",
        best["inner_RMSE"]
    )


    # --------------------------------------------------------
    # FIT SELECTED MODEL
    # --------------------------------------------------------

    final_model = build_model(
        best_params
    )

    final_model.fit(
        X_train_outer,
        y_train_outer
    )


    # --------------------------------------------------------
    # TRAIN PERFORMANCE
    # --------------------------------------------------------

    train_pred = final_model.predict(
        X_train_outer
    )

    train_metric = calculate_metrics(
        y_train_outer,
        train_pred
    )


    # --------------------------------------------------------
    # OUTER TEST PERFORMANCE
    # --------------------------------------------------------

    test_pred = final_model.predict(
        X_test_outer
    )

    test_metric = calculate_metrics(
        y_test_outer,
        test_pred
    )


    rmse_gap = (
        test_metric["RMSE"]
        - train_metric["RMSE"]
    )

    r2_gap = (
        train_metric["R2"]
        - test_metric["R2"]
    )


    print(
        "\nTRAIN"
    )

    print(train_metric)

    print(
        "OUTER TEST"
    )

    print(test_metric)

    print(
        "RMSE gap:",
        rmse_gap
    )

    print(
        "R2 gap:",
        r2_gap
    )


    # --------------------------------------------------------
    # SAVE FOLD RESULT
    # --------------------------------------------------------

    fold_rows.append(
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

            "RMSE_gap":
                rmse_gap,

            "R2_gap":
                r2_gap,

            **{
                f"best_{k}":
                    v
                for k, v
                in best_params.items()
            },

            "inner_RMSE":
                best["inner_RMSE"],
        }
    )


    # --------------------------------------------------------
    # SAVE CONFIG SEARCH
    # --------------------------------------------------------

    inner_df["outer_fold"] = (
        outer_fold
    )

    config_rows.extend(
        inner_df.to_dict(
            "records"
        )
    )


    # --------------------------------------------------------
    # SAVE OUTER PREDICTIONS
    # --------------------------------------------------------

    for idx, pred in zip(
        outer_test_idx,
        test_pred
    ):

        prediction_rows.append(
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
# FINAL SUMMARIES
# ============================================================

fold_df = pd.DataFrame(
    fold_rows
)

prediction_df = pd.DataFrame(
    prediction_rows
)

configs_df = pd.DataFrame(
    config_rows
)


# ============================================================
# POOLED OUTER PERFORMANCE
# ============================================================

pooled = calculate_metrics(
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
    "REGULARIZED RF RESULT"
)

print(
    "========================================"
)

print(
    "\nFold results:"
)

print(
    fold_df[
        [
            "outer_fold",
            "train_RMSE",
            "test_RMSE",
            "train_R2",
            "test_R2",
            "RMSE_gap",
            "R2_gap",
        ]
    ].to_string(index=False)
)


print(
    "\nPooled outer-test metrics:"
)

print(
    pooled
)


print(
    "\nMean outer RMSE:",
    fold_df[
        "test_RMSE"
    ].mean()
)

print(
    "Std outer RMSE:",
    fold_df[
        "test_RMSE"
    ].std()
)

print(
    "Mean outer R2:",
    fold_df[
        "test_R2"
    ].mean()
)

print(
    "Std outer R2:",
    fold_df[
        "test_R2"
    ].std()
)

print(
    "\nMean train RMSE:",
    fold_df[
        "train_RMSE"
    ].mean()
)

print(
    "Mean train R2:",
    fold_df[
        "train_R2"
    ].mean()
)

print(
    "\nMean RMSE generalization gap:",
    fold_df[
        "RMSE_gap"
    ].mean()
)

print(
    "Mean R2 generalization gap:",
    fold_df[
        "R2_gap"
    ].mean()
)


# ============================================================
# PARAMETER SELECTION FREQUENCY
# ============================================================

print(
    "\n=== SELECTED PARAMETERS BY FOLD ==="
)

print(
    fold_df[
        [
            "outer_fold",
            "best_n_estimators",
            "best_max_features",
            "best_min_samples_leaf",
            "best_min_samples_split",
            "best_max_depth",
        ]
    ].to_string(index=False)
)


# ============================================================
# SAVE
# ============================================================

fold_df.to_csv(
    FOLD_OUT,
    index=False
)

prediction_df.to_csv(
    PRED_OUT,
    index=False
)

configs_df.to_csv(
    CONFIG_OUT,
    index=False
)


print(
    "\nFold results:",
    FOLD_OUT
)

print(
    "Predictions:",
    PRED_OUT
)

print(
    "Configuration search:",
    CONFIG_OUT
)