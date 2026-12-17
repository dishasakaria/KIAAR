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
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline


# ============================================================
# PATHS
# ============================================================

BASE = Path(__file__).resolve().parent
PROC = BASE / "data" / "processed"

FEATURES = PROC / "disha_feature_universe.csv"
MASTER = PROC / "master_daily.csv"

FOLD_OUT = PROC / "disha_irrigation_decision_folds.csv"
PRED_OUT = PROC / "disha_irrigation_decision_predictions.csv"


# ============================================================
# LOAD FEATURE UNIVERSE
# ============================================================

print("Loading feature universe...")

df = pd.read_csv(
    FEATURES,
    low_memory=False,
)

df["plot_id"] = (
    df["plot_id"]
    .astype(str)
    .str.strip()
)

df["thermal_date"] = pd.to_datetime(
    df["thermal_date"],
    errors="coerce",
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
    ],
)

master["plot_id"] = (
    master["plot_id"]
    .astype(str)
    .str.strip()
)

master["date"] = pd.to_datetime(
    master["date"],
    errors="coerce",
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
# FULL 62-FEATURE UNIVERSE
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
    dict.fromkeys(ALL_FEATURES)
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

groups = df[
    "plot_id"
].copy()


# ============================================================
# NESTED GROUPED CV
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
        groups=groups,
    )
)


# ============================================================
# MODEL SEARCH
#
# Use the regularization region that performed reasonably
# well previously, rather than tuning thousands of models.
# ============================================================

PARAMETERS = [

    {
        "n_estimators": 300,
        "max_features": 0.3,
        "min_samples_leaf": 5,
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
        "min_samples_leaf": 5,
        "min_samples_split": 2,
        "max_depth": 10,
    },
]


def build_model(params):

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


def regression_metrics(
    y_true,
    y_pred,
):

    return {
        "MAE":
            mean_absolute_error(
                y_true,
                y_pred,
            ),

        "RMSE":
            np.sqrt(
                mean_squared_error(
                    y_true,
                    y_pred,
                )
            ),

        "R2":
            r2_score(
                y_true,
                y_pred,
            ),
    }


# ============================================================
# OUTER LOOP
# ============================================================

fold_rows = []
prediction_rows = []


for outer_fold, (
    train_idx,
    test_idx,
) in enumerate(
    outer_folds,
    start=1,
):

    print(
        "\n======================================"
    )

    print(
        f"OUTER FOLD {outer_fold}/5"
    )

    X_train = X.iloc[
        train_idx
    ]

    y_train = y.iloc[
        train_idx
    ]

    g_train = groups.iloc[
        train_idx
    ]

    X_test = X.iloc[
        test_idx
    ]

    y_test = y.iloc[
        test_idx
    ]


    # ========================================================
    # INNER MODEL SELECTION
    # ========================================================

    print(
        "Selecting model using inner folds..."
    )

    candidate_rows = []

    inner_folds = list(
        inner_cv.split(
            X_train,
            y_train,
            groups=g_train,
        )
    )

    for config_id, params in enumerate(
        PARAMETERS,
        start=1,
    ):

        preds = np.full(
            len(y_train),
            np.nan,
        )

        for (
            inner_train_idx,
            inner_valid_idx,
        ) in inner_folds:

            model = build_model(
                params
            )

            model.fit(
                X_train.iloc[
                    inner_train_idx
                ],
                y_train.iloc[
                    inner_train_idx
                ],
            )

            preds[
                inner_valid_idx
            ] = model.predict(
                X_train.iloc[
                    inner_valid_idx
                ]
            )

        score = regression_metrics(
            y_train,
            preds,
        )

        candidate_rows.append(
            {
                "config_id":
                    config_id,

                **params,

                "inner_RMSE":
                    score["RMSE"],

                "inner_MAE":
                    score["MAE"],

                "inner_R2":
                    score["R2"],
            }
        )


    candidates = pd.DataFrame(
        candidate_rows
    ).sort_values(
        "inner_RMSE"
    )

    best = candidates.iloc[0]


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


    # ========================================================
    # FIT FINAL MODEL ON OUTER TRAINING DATA
    # ========================================================

    model = build_model(
        best_params
    )

    model.fit(
        X_train,
        y_train,
    )


    train_pred = model.predict(
        X_train
    )

    test_pred = model.predict(
        X_test
    )


    train_metrics = regression_metrics(
        y_train,
        train_pred,
    )

    test_metrics = regression_metrics(
        y_test,
        test_pred,
    )


    # ========================================================
    # TRAIN-DERIVED IRRIGATION THRESHOLD
    #
    # 75th percentile of TRAINING depletion only.
    # ========================================================

    threshold = np.percentile(
        y_train,
        75,
    )


    y_train_high = (
        y_train >= threshold
    ).astype(int)

    y_test_high = (
        y_test >= threshold
    ).astype(int)

    pred_train_high = (
        train_pred >= threshold
    ).astype(int)

    pred_test_high = (
        test_pred >= threshold
    ).astype(int)


    # ========================================================
    # DECISION METRICS
    # ========================================================

    precision = precision_score(
        y_test_high,
        pred_test_high,
        zero_division=0,
    )

    recall = recall_score(
        y_test_high,
        pred_test_high,
        zero_division=0,
    )

    f1 = f1_score(
        y_test_high,
        pred_test_high,
        zero_division=0,
    )

    # Continuous prediction allows threshold metrics such
    # as ROC-AUC and PR-AUC.
    try:

        roc_auc = roc_auc_score(
            y_test_high,
            test_pred,
        )

    except ValueError:

        roc_auc = np.nan


    try:

        pr_auc = average_precision_score(
            y_test_high,
            test_pred,
        )

    except ValueError:

        pr_auc = np.nan


    cm = confusion_matrix(
        y_test_high,
        pred_test_high,
        labels=[0, 1],
    )

    tn, fp, fn, tp = cm.ravel()


    # ========================================================
    # PRINT
    # ========================================================

    print(
        "\nSelected parameters:"
    )

    print(
        best_params
    )

    print(
        "\nTrain:"
    )

    print(
        train_metrics
    )

    print(
        "\nOuter test:"
    )

    print(
        test_metrics
    )

    print(
        "\nTraining-derived high-need threshold:",
        threshold,
        "mm",
    )

    print(
        "\nDecision metrics:"
    )

    print(
        "Precision:",
        precision,
    )

    print(
        "Recall:",
        recall,
    )

    print(
        "F1:",
        f1,
    )

    print(
        "ROC-AUC:",
        roc_auc,
    )

    print(
        "PR-AUC:",
        pr_auc,
    )

    print(
        "TN / FP / FN / TP:",
        tn,
        fp,
        fn,
        tp,
    )


    # ========================================================
    # SAVE FOLD RESULT
    # ========================================================

    fold_rows.append(
        {
            "outer_fold":
                outer_fold,

            "train_rows":
                len(train_idx),

            "test_rows":
                len(test_idx),

            "train_plots":
                groups.iloc[
                    train_idx
                ].nunique(),

            "test_plots":
                groups.iloc[
                    test_idx
                ].nunique(),

            "threshold_mm":
                threshold,

            "train_MAE":
                train_metrics["MAE"],

            "train_RMSE":
                train_metrics["RMSE"],

            "train_R2":
                train_metrics["R2"],

            "test_MAE":
                test_metrics["MAE"],

            "test_RMSE":
                test_metrics["RMSE"],

            "test_R2":
                test_metrics["R2"],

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

            **{
                f"best_{key}":
                    value
                for key, value
                in best_params.items()
            },
        }
    )


    # ========================================================
    # SAVE OUTER PREDICTIONS
    # ========================================================

    for idx, prediction in zip(
        test_idx,
        test_pred,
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
                    prediction,

                "irrigation_threshold_mm":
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

                "outer_fold":
                    outer_fold,
            }
        )


# ============================================================
# FINAL RESULTS
# ============================================================

fold_df = pd.DataFrame(
    fold_rows
)

prediction_df = pd.DataFrame(
    prediction_rows
)


# ============================================================
# POOLED DECISION PERFORMANCE
# ============================================================

pooled_y = (
    prediction_df[
        "observed_high_need"
    ]
)

pooled_pred = (
    prediction_df[
        "predicted_high_need"
    ]
)

pooled_score = (
    prediction_df[
        "predicted_depletion_mm"
    ]
)

pooled_threshold = (
    prediction_df[
        "irrigation_threshold_mm"
    ]
)


pooled_precision = precision_score(
    pooled_y,
    pooled_pred,
    zero_division=0,
)

pooled_recall = recall_score(
    pooled_y,
    pooled_pred,
    zero_division=0,
)

pooled_f1 = f1_score(
    pooled_y,
    pooled_pred,
    zero_division=0,
)


try:

    pooled_roc_auc = roc_auc_score(
        pooled_y,
        pooled_score,
    )

except ValueError:

    pooled_roc_auc = np.nan


try:

    pooled_pr_auc = average_precision_score(
        pooled_y,
        pooled_score,
    )

except ValueError:

    pooled_pr_auc = np.nan


pooled_regression = regression_metrics(
    prediction_df[
        "observed_depletion_mm"
    ],
    prediction_df[
        "predicted_depletion_mm"
    ],
)


# ============================================================
# REPORT
# ============================================================

print(
    "\n=========================================="
)

print(
    "IRRIGATION DECISION VALIDATION"
)

print(
    "=========================================="
)

print(
    "\nFold performance:"
)

print(
    fold_df[
        [
            "outer_fold",
            "test_RMSE",
            "test_R2",
            "precision",
            "recall",
            "F1",
            "ROC_AUC",
            "PR_AUC",
            "RMSE_gap",
            "R2_gap",
        ]
    ]
    .to_string(index=False)
)


print(
    "\n=== POOLED OUTER TEST ==="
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
    pooled_precision,
)

print(
    "Recall:",
    pooled_recall,
)

print(
    "F1:",
    pooled_f1,
)

print(
    "ROC-AUC:",
    pooled_roc_auc,
)

print(
    "PR-AUC:",
    pooled_pr_auc,
)


print(
    "\nMean test RMSE:",
    fold_df[
        "test_RMSE"
    ].mean()
)

print(
    "Std test RMSE:",
    fold_df[
        "test_RMSE"
    ].std()
)

print(
    "Mean test R2:",
    fold_df[
        "test_R2"
    ].mean()
)

print(
    "Mean F1:",
    fold_df[
        "F1"
    ].mean()
)

print(
    "Std F1:",
    fold_df[
        "F1"
    ].std()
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