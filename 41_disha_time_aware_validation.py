from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)
from sklearn.pipeline import Pipeline


# ============================================================
# PATHS
# ============================================================

BASE = Path(__file__).resolve().parent
PROC = BASE / "data" / "processed"

FEATURES = PROC / "disha_feature_universe_causal.csv"
MASTER = PROC / "master_daily.csv"

FOLD_OUT = PROC / "disha_time_aware_folds.csv"
PRED_OUT = PROC / "disha_time_aware_predictions.csv"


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

df["year"] = (
    df["thermal_date"]
    .dt.year
)

df["date_key"] = (
    df["thermal_date"]
    .dt.strftime("%Y-%m-%d")
)


# ============================================================
# TARGET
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
        [
            "plot_id",
            "date_key",
        ]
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
    subset=[
        "depletion_mm",
        "year",
    ]
).copy()


# ============================================================
# 62 FEATURES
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
            c
            for c in cols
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

if len(ALL_FEATURES) != 62:

    raise RuntimeError(
        f"Expected 62 features, found "
        f"{len(ALL_FEATURES)}"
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

years = df[
    "year"
].astype(int)

plots = df[
    "plot_id"
]


# ============================================================
# MODEL CONFIGURATIONS
#
# These are deliberately taken from the region that performed
# best in the earlier nested/grouped experiments.
# ============================================================

PARAMETERS = [

    {
        "config_id": 1,
        "n_estimators": 300,
        "max_features": 0.3,
        "min_samples_leaf": 5,
        "min_samples_split": 2,
        "max_depth": None,
    },

    {
        "config_id": 2,
        "n_estimators": 300,
        "max_features": 0.5,
        "min_samples_leaf": 2,
        "min_samples_split": 2,
        "max_depth": None,
    },

    {
        "config_id": 3,
        "n_estimators": 300,
        "max_features": 0.5,
        "min_samples_leaf": 3,
        "min_samples_split": 2,
        "max_depth": None,
    },

    {
        "config_id": 4,
        "n_estimators": 300,
        "max_features": 0.5,
        "min_samples_leaf": 5,
        "min_samples_split": 2,
        "max_depth": None,
    },

    {
        "config_id": 5,
        "n_estimators": 300,
        "max_features": 0.5,
        "min_samples_leaf": 5,
        "min_samples_split": 2,
        "max_depth": 10,
    },
]


# ============================================================
# MODEL
# ============================================================

def build_model(params):

    params = {
        k: v
        for k, v in params.items()
        if k != "config_id"
    }

    return Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    add_indicator=True,
                ),
            ),
            (
                "rf",
                RandomForestRegressor(
                    **params,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


# ============================================================
# METRICS
# ============================================================

def regression_metrics(
    actual,
    predicted,
):

    return {
        "MAE":
            mean_absolute_error(
                actual,
                predicted,
            ),

        "RMSE":
            np.sqrt(
                mean_squared_error(
                    actual,
                    predicted,
                )
            ),

        "R2":
            r2_score(
                actual,
                predicted,
            ),
    }


# ============================================================
# TIME-BASED FOLDS
#
# We need enough historical years before testing.
#
# Fold 1:
# train <= 2021 → test 2022
#
# Fold 2:
# train <= 2022 → test 2023
#
# Fold 3:
# train <= 2023 → test 2024
#
# Fold 4:
# train <= 2024 → test 2025
#
# This is expanding-origin validation.
# ============================================================

TEST_YEARS = [
    2022,
    2023,
    2024,
    2025,
]


fold_rows = []
prediction_rows = []


for test_year in TEST_YEARS:

    train_year_max = (
        test_year - 1
    )

    train_mask = (
        years <= train_year_max
    )

    test_mask = (
        years == test_year
    )

    train_idx = np.where(
        train_mask
    )[0]

    test_idx = np.where(
        test_mask
    )[0]

    if len(train_idx) == 0:
        continue

    if len(test_idx) == 0:
        continue


    print(
        "\n=========================================="
    )

    print(
        f"TIME FOLD: TEST {test_year}"
    )

    print(
        f"Train years: "
        f"{years.iloc[train_idx].min()}–"
        f"{years.iloc[train_idx].max()}"
    )

    print(
        f"Test year: {test_year}"
    )

    print(
        "Training rows:",
        len(train_idx)
    )

    print(
        "Testing rows:",
        len(test_idx)
    )

    print(
        "Training plots:",
        plots.iloc[
            train_idx
        ].nunique()
    )

    print(
        "Testing plots:",
        plots.iloc[
            test_idx
        ].nunique()
    )


    # ========================================================
    # INNER TIME VALIDATION
    #
    # Select hyperparameters only from earlier years inside
    # the outer training period.
    #
    # Example for test=2025:
    # outer train <=2024
    #
    # inner:
    # <=2021 -> 2022
    # <=2022 -> 2023
    # <=2023 -> 2024
    # ========================================================

    available_train_years = sorted(
        years.iloc[
            train_idx
        ].unique()
    )

    inner_test_years = [
        yr
        for yr in available_train_years
        if yr >= 2022
    ]

    inner_test_years = (
        inner_test_years[-3:]
    )

    if len(inner_test_years) == 0:

        # Very early fallback, but this shouldn't normally
        # happen with our test-year configuration.
        inner_test_years = [
            available_train_years[-1]
        ]


    print(
        "\nInner validation years:",
        inner_test_years
    )


    inner_results = []


    for params in PARAMETERS:

        inner_predictions = []
        inner_actual = []


        for inner_test_year in inner_test_years:

            inner_train_mask = (
                years.iloc[
                    train_idx
                ] < inner_test_year
            )

            inner_test_mask = (
                years.iloc[
                    train_idx
                ] == inner_test_year
            )

            inner_train_rel = np.where(
                inner_train_mask
            )[0]

            inner_test_rel = np.where(
                inner_test_mask
            )[0]

            if (
                len(inner_train_rel) == 0
                or len(inner_test_rel) == 0
            ):
                continue


            model = build_model(
                params
            )

            X_outer_train = X.iloc[
                train_idx
            ]

            y_outer_train = y.iloc[
                train_idx
            ]


            model.fit(
                X_outer_train.iloc[
                    inner_train_rel
                ],
                y_outer_train.iloc[
                    inner_train_rel
                ]
            )


            preds = model.predict(
                X_outer_train.iloc[
                    inner_test_rel
                ]
            )

            actual = (
                y_outer_train.iloc[
                    inner_test_rel
                ]
            )


            inner_predictions.extend(
                preds.tolist()
            )

            inner_actual.extend(
                actual.tolist()
            )


        if len(inner_actual) == 0:

            continue


        score = regression_metrics(
            inner_actual,
            inner_predictions
        )


        inner_results.append(
            {
                **params,
                "inner_RMSE":
                    score["RMSE"],
                "inner_MAE":
                    score["MAE"],
                "inner_R2":
                    score["R2"],
            }
        )


    inner_df = pd.DataFrame(
        inner_results
    )

    if inner_df.empty:

        raise RuntimeError(
            f"No inner validation data "
            f"for test year {test_year}"
        )


    best_inner = (
        inner_df
        .sort_values(
            "inner_RMSE"
        )
        .iloc[0]
    )


    best_params = {

        "n_estimators":
            int(
                best_inner[
                    "n_estimators"
                ]
            ),

        "max_features":
            float(
                best_inner[
                    "max_features"
                ]
            ),

        "min_samples_leaf":
            int(
                best_inner[
                    "min_samples_leaf"
                ]
            ),

        "min_samples_split":
            int(
                best_inner[
                    "min_samples_split"
                ]
            ),

        "max_depth":
            None
            if pd.isna(
                best_inner[
                    "max_depth"
                ]
            )
            else int(
                best_inner[
                    "max_depth"
                ]
            ),
    }


    print(
        "\nSelected parameters:"
    )

    print(
        best_params
    )

    print(
        "Inner RMSE:",
        best_inner["inner_RMSE"]
    )


    # ========================================================
    # FIT OUTER MODEL
    # ========================================================

    model = build_model(
        best_params
    )

    model.fit(
        X.iloc[
            train_idx
        ],
        y.iloc[
            train_idx
        ]
    )


    # ========================================================
    # TRAIN PERFORMANCE
    # ========================================================

    train_pred = model.predict(
        X.iloc[
            train_idx
        ]
    )

    train_metrics = regression_metrics(
        y.iloc[
            train_idx
        ],
        train_pred
    )


    # ========================================================
    # FUTURE-YEAR TEST
    # ========================================================

    test_pred = model.predict(
        X.iloc[
            test_idx
        ]
    )

    test_metrics = regression_metrics(
        y.iloc[
            test_idx
        ],
        test_pred
    )


    # ========================================================
    # TRAIN-DERIVED IRRIGATION THRESHOLD
    # ========================================================

    threshold = np.percentile(
        y.iloc[
            train_idx
        ],
        75
    )


    observed_high = (
        y.iloc[
            test_idx
        ]
        >= threshold
    ).astype(int)


    predicted_high = (
        test_pred
        >= threshold
    ).astype(int)


    precision = precision_score(
        observed_high,
        predicted_high,
        zero_division=0
    )

    recall = recall_score(
        observed_high,
        predicted_high,
        zero_division=0
    )

    f1 = f1_score(
        observed_high,
        predicted_high,
        zero_division=0
    )


    try:

        roc_auc = roc_auc_score(
            observed_high,
            test_pred
        )

    except ValueError:

        roc_auc = np.nan


    try:

        pr_auc = average_precision_score(
            observed_high,
            test_pred
        )

    except ValueError:

        pr_auc = np.nan


    tn, fp, fn, tp = confusion_matrix(
        observed_high,
        predicted_high,
        labels=[0, 1]
    ).ravel()


    # ========================================================
    # PRINT
    # ========================================================

    print(
        "\nTRAIN:"
    )

    print(
        train_metrics
    )

    print(
        "\nFUTURE TEST:"
    )

    print(
        test_metrics
    )

    print(
        "\n75th-percentile training threshold:",
        threshold
    )

    print(
        "Precision:",
        precision
    )

    print(
        "Recall:",
        recall
    )

    print(
        "F1:",
        f1
    )

    print(
        "ROC-AUC:",
        roc_auc
    )

    print(
        "PR-AUC:",
        pr_auc
    )

    print(
        "TN FP FN TP:",
        tn,
        fp,
        fn,
        tp
    )


    # ========================================================
    # SAVE FOLD
    # ========================================================

    fold_rows.append(
        {
            "test_year":
                test_year,

            "train_start_year":
                int(
                    years.iloc[
                        train_idx
                    ].min()
                ),

            "train_end_year":
                train_year_max,

            "train_rows":
                len(train_idx),

            "test_rows":
                len(test_idx),

            "train_plots":
                plots.iloc[
                    train_idx
                ].nunique(),

            "test_plots":
                plots.iloc[
                    test_idx
                ].nunique(),

            "inner_RMSE":
                best_inner[
                    "inner_RMSE"
                ],

            "train_MAE":
                train_metrics[
                    "MAE"
                ],

            "train_RMSE":
                train_metrics[
                    "RMSE"
                ],

            "train_R2":
                train_metrics[
                    "R2"
                ],

            "test_MAE":
                test_metrics[
                    "MAE"
                ],

            "test_RMSE":
                test_metrics[
                    "RMSE"
                ],

            "test_R2":
                test_metrics[
                    "R2"
                ],

            "RMSE_gap":
                (
                    test_metrics["RMSE"]
                    - train_metrics["RMSE"]
                ),

            "R2_gap":
                (
                    train_metrics["R2"]
                    - test_metrics["R2"]
                ),

            "threshold_mm":
                threshold,

            "precision":
                precision,

            "recall":
                recall,

            "F1":
                f1,

            "ROC_AUC":
                roc_auc,

            "PR_AUC":
                pr_auc,

            "TN":
                tn,

            "FP":
                fp,

            "FN":
                fn,

            "TP":
                tp,

            **{
                f"best_{k}":
                    v
                for k, v
                in best_params.items()
            },
        }
    )


    # ========================================================
    # SAVE PREDICTIONS
    # ========================================================

    for idx, prediction in zip(
        test_idx,
        test_pred
    ):

        prediction_rows.append(
            {
                "plot_id":
                    df.iloc[idx]["plot_id"],

                "thermal_date":
                    df.iloc[idx][
                        "thermal_date"
                    ],

                "test_year":
                    test_year,

                "observed_depletion_mm":
                    y.iloc[idx],

                "predicted_depletion_mm":
                    prediction,

                "threshold_mm":
                    threshold,

                "observed_high_need":
                    int(
                        y.iloc[idx]
                        >= threshold
                    ),

                "predicted_high_need":
                    int(
                        prediction
                        >= threshold
                    ),
            }
        )


# ============================================================
# FINAL DATAFRAMES
# ============================================================

fold_df = pd.DataFrame(
    fold_rows
)

prediction_df = pd.DataFrame(
    prediction_rows
)


# ============================================================
# POOLED FUTURE-YEAR PERFORMANCE
# ============================================================

pooled_regression = regression_metrics(
    prediction_df[
        "observed_depletion_mm"
    ],
    prediction_df[
        "predicted_depletion_mm"
    ]
)


pooled_precision = precision_score(
    prediction_df[
        "observed_high_need"
    ],
    prediction_df[
        "predicted_high_need"
    ],
    zero_division=0
)


pooled_recall = recall_score(
    prediction_df[
        "observed_high_need"
    ],
    prediction_df[
        "predicted_high_need"
    ],
    zero_division=0
)


pooled_f1 = f1_score(
    prediction_df[
        "observed_high_need"
    ],
    prediction_df[
        "predicted_high_need"
    ],
    zero_division=0
)


try:

    pooled_roc_auc = roc_auc_score(
        prediction_df[
            "observed_high_need"
        ],
        prediction_df[
            "predicted_depletion_mm"
        ]
    )

except ValueError:

    pooled_roc_auc = np.nan


try:

    pooled_pr_auc = average_precision_score(
        prediction_df[
            "observed_high_need"
        ],
        prediction_df[
            "predicted_depletion_mm"
        ]
    )

except ValueError:

    pooled_pr_auc = np.nan


# ============================================================
# FINAL REPORT
# ============================================================

print(
    "\n=============================================="
)

print(
    "TIME-AWARE VALIDATION SUMMARY"
)

print(
    "=============================================="
)

print(
    "\nPer-year performance:"
)

print(
    fold_df[
        [
            "test_year",
            "train_start_year",
            "train_end_year",
            "train_RMSE",
            "test_RMSE",
            "train_R2",
            "test_R2",
            "RMSE_gap",
            "R2_gap",
            "precision",
            "recall",
            "F1",
            "ROC_AUC",
            "PR_AUC",
        ]
    ].to_string(index=False)
)


print(
    "\n=== POOLED FUTURE-YEAR TEST ==="
)

print(
    "Regression:"
)

print(
    pooled_regression
)

print(
    "\nDecision:"
)

print(
    "Precision:",
    pooled_precision
)

print(
    "Recall:",
    pooled_recall
)

print(
    "F1:",
    pooled_f1
)

print(
    "ROC-AUC:",
    pooled_roc_auc
)

print(
    "PR-AUC:",
    pooled_pr_auc
)


print(
    "\nMean future-year RMSE:",
    fold_df[
        "test_RMSE"
    ].mean()
)

print(
    "Std future-year RMSE:",
    fold_df[
        "test_RMSE"
    ].std()
)

print(
    "Mean future-year R2:",
    fold_df[
        "test_R2"
    ].mean()
)

print(
    "Mean future-year F1:",
    fold_df[
        "F1"
    ].mean()
)

print(
    "\nMean RMSE gap:",
    fold_df[
        "RMSE_gap"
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
    PRED_OUT,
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