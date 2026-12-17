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
)
from sklearn.pipeline import Pipeline


# ============================================================
# PATHS
# ============================================================

BASE = Path(__file__).resolve().parent
PROC = BASE / "data" / "processed"

FEATURES = PROC / "disha_feature_universe_causal.csv"

OUT_FOLDS = (
    PROC
    / "disha_causal_baseline_sensitivity_folds.csv"
)

OUT_SUMMARY = (
    PROC
    / "disha_causal_baseline_sensitivity_summary.csv"
)

OUT_PRED = (
    PROC
    / "disha_causal_baseline_sensitivity_predictions.csv"
)


# ============================================================
# THE SAME 62-FEATURE UNIVERSE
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


BASELINE_FEATURES = list(
    dict.fromkeys(
        feature
        for group in FEATURE_GROUPS.values()
        for feature in group
    )
)


assert len(BASELINE_FEATURES) == 62


# ============================================================
# SENSITIVITY SETS
# ============================================================

FEATURE_SETS = {

    "causal_62": BASELINE_FEATURES,

    "without_causal_cwsi": [
        f
        for f in BASELINE_FEATURES
        if f != "cwsi_relative"
    ],

    "without_all_3_causal_normalized": [
        f
        for f in BASELINE_FEATURES
        if f not in {
            "cwsi_relative",
            "thermal_stress_percentile",
            "sar_vv_robust_z",
        }
    ],
}


# ============================================================
# LOAD
# ============================================================

print(
    "Loading causal feature universe..."
)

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
# ============================================================
# LOAD DEPLETION TARGET
# ============================================================

print(
    "\nLoading depletion target..."
)

master = pd.read_csv(
    PROC / "master_daily.csv",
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

master["depletion_mm"] = pd.to_numeric(
    master["depletion_mm"],
    errors="coerce",
)

master = (
    master[
        [
            "plot_id",
            "date",
            "depletion_mm",
        ]
    ]
    .drop_duplicates(
        [
            "plot_id",
            "date",
        ]
    )
)

df = df.merge(
    master,
    left_on=[
        "plot_id",
        "thermal_date",
    ],
    right_on=[
        "plot_id",
        "date",
    ],
    how="left",
    validate="many_to_one",
)

df = df.drop(
    columns=["date"]
)

df["depletion_mm"] = pd.to_numeric(
    df["depletion_mm"],
    errors="coerce",
)

print(
    "Target valid:",
    df["depletion_mm"].notna().sum()
)

df["year"] = (
    df["thermal_date"]
    .dt.year
)
print(
    "Rows:",
    len(df)
)

print(
    "Plots:",
    df["plot_id"].nunique()
)

print(
    "Candidate baseline features:",
    len(BASELINE_FEATURES)
)


# ============================================================
# FEATURE AVAILABILITY
# ============================================================

print(
    "\nCausal feature availability:"
)

print(
    df[
        [
            "cwsi_relative",
            "thermal_stress_percentile",
            "sar_vv_robust_z",
        ]
    ]
    .notna()
    .sum()
    .to_string()
)


# ============================================================
# MODEL
# ============================================================

# Fixed parameters.
#
# These are deliberately NOT retuned here.
# This experiment is a feature-sensitivity test.
#
# They correspond to the strong time-aware RF configuration
# already identified in the previous validation work.

PARAMETERS = {
    "n_estimators": 300,
    "max_features": 0.5,
    "min_samples_leaf": 2,
    "min_samples_split": 2,
    "max_depth": None,
    "random_state": 42,
    "n_jobs": -1,
}


def make_model():

    return Pipeline(
        [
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
                    **PARAMETERS
                ),
            ),
        ]
    )


# ============================================================
# METRICS
# ============================================================

def regression_metrics(
    y_true,
    y_pred,
):

    mse = mean_squared_error(
        y_true,
        y_pred,
    )

    return {
        "MAE":
            mean_absolute_error(
                y_true,
                y_pred,
            ),

        "RMSE":
            np.sqrt(mse),

        "R2":
            r2_score(
                y_true,
                y_pred,
            ),
    }


# ============================================================
# TIME-AWARE VALIDATION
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

    print(
        "\n=========================================="
    )

    print(
        f"TEST YEAR: {test_year}"
    )

    print(
        "=========================================="
    )

    train = df[
        df["year"] < test_year
    ].copy()

    test = df[
        df["year"] == test_year
    ].copy()

    train = train[
        train["depletion_mm"].notna()
    ]

    test = test[
        test["depletion_mm"].notna()
    ]

    print(
        "Training rows:",
        len(train)
    )

    print(
        "Testing rows:",
        len(test)
    )


    # --------------------------------------------------------
    # Threshold from TRAINING DATA ONLY
    # --------------------------------------------------------

    threshold = train[
        "depletion_mm"
    ].quantile(
        0.75
    )


    for label, features in FEATURE_SETS.items():

        print(
            f"\nRunning: {label}"
        )

        print(
            "Features:",
            len(features)
        )


        X_train = train[
            features
        ]

        y_train = train[
            "depletion_mm"
        ]

        X_test = test[
            features
        ]

        y_test = test[
            "depletion_mm"
        ]


        model = make_model()

        model.fit(
            X_train,
            y_train,
        )


        pred_train = model.predict(
            X_train
        )

        pred_test = model.predict(
            X_test
        )


        train_reg = regression_metrics(
            y_train,
            pred_train,
        )

        test_reg = regression_metrics(
            y_test,
            pred_test,
        )


        # ----------------------------------------------------
        # Irrigation decision classification.
        # Threshold remains training-derived.
        # ----------------------------------------------------

        actual_high = (
            y_test
            >= threshold
        ).astype(int)

        predicted_high = (
            pred_test
            >= threshold
        ).astype(int)


        precision = precision_score(
            actual_high,
            predicted_high,
            zero_division=0,
        )

        recall = recall_score(
            actual_high,
            predicted_high,
            zero_division=0,
        )

        f1 = f1_score(
            actual_high,
            predicted_high,
            zero_division=0,
        )


        if (
            len(
                np.unique(
                    actual_high
                )
            )
            > 1
        ):

            roc_auc = roc_auc_score(
                actual_high,
                pred_test,
            )

            pr_auc = average_precision_score(
                actual_high,
                pred_test,
            )

        else:

            roc_auc = np.nan
            pr_auc = np.nan


        fold_rows.append(
            {
                "test_year":
                    test_year,

                "model":
                    label,

                "n_features":
                    len(features),

                "train_rows":
                    len(train),

                "test_rows":
                    len(test),

                "train_RMSE":
                    train_reg["RMSE"],

                "test_RMSE":
                    test_reg["RMSE"],

                "train_MAE":
                    train_reg["MAE"],

                "test_MAE":
                    test_reg["MAE"],

                "train_R2":
                    train_reg["R2"],

                "test_R2":
                    test_reg["R2"],

                "RMSE_gap":
                    (
                        test_reg["RMSE"]
                        -
                        train_reg["RMSE"]
                    ),

                "R2_gap":
                    (
                        train_reg["R2"]
                        -
                        test_reg["R2"]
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
            }
        )


        # ----------------------------------------------------
        # Save predictions.
        # ----------------------------------------------------

        for (
            (_, test_row),
            prediction,
        ) in zip(
            test.iterrows(),
            pred_test,
        ):

            prediction_rows.append(
                {
                    "test_year":
                        test_year,

                    "model":
                        label,

                    "plot_id":
                        test_row[
                            "plot_id"
                        ],

                    "thermal_date":
                        test_row[
                            "thermal_date"
                        ],

                    "observed_depletion_mm":
                        test_row[
                            "depletion_mm"
                        ],

                    "predicted_depletion_mm":
                        prediction,

                    "training_threshold_mm":
                        threshold,
                }
            )


# ============================================================
# RESULTS
# ============================================================

folds = pd.DataFrame(
    fold_rows
)

predictions = pd.DataFrame(
    prediction_rows
)


summary = (
    folds
    .groupby(
        "model"
    )
    .agg(
        n_features=(
            "n_features",
            "first",
        ),

        mean_test_RMSE=(
            "test_RMSE",
            "mean",
        ),

        std_test_RMSE=(
            "test_RMSE",
            "std",
        ),

        mean_test_MAE=(
            "test_MAE",
            "mean",
        ),

        mean_test_R2=(
            "test_R2",
            "mean",
        ),

        mean_train_RMSE=(
            "train_RMSE",
            "mean",
        ),

        mean_RMSE_gap=(
            "RMSE_gap",
            "mean",
        ),

        mean_precision=(
            "precision",
            "mean",
        ),

        mean_recall=(
            "recall",
            "mean",
        ),

        mean_F1=(
            "F1",
            "mean",
        ),

        mean_ROC_AUC=(
            "ROC_AUC",
            "mean",
        ),

        mean_PR_AUC=(
            "PR_AUC",
            "mean",
        ),
    )
    .reset_index()
)


print(
    "\n=========================================="
)

print(
    "CAUSAL FEATURE SENSITIVITY"
)

print(
    "=========================================="
)

print(
    summary.to_string(
        index=False
    )
)


# ============================================================
# POOLED TEST METRICS
# ============================================================

print(
    "\n=========================================="
)

print(
    "POOLED FUTURE-YEAR RESULTS"
)

print(
    "=========================================="
)


pooled_rows = []


for label in FEATURE_SETS:

    p = predictions[
        predictions["model"]
        == label
    ].copy()


    y_true = p[
        "observed_depletion_mm"
    ]

    y_pred = p[
        "predicted_depletion_mm"
    ]


    reg = regression_metrics(
        y_true,
        y_pred,
    )


    # Overall decision classification uses
    # each observation's training-derived threshold.
    actual_high = (
        y_true
        >= p[
            "training_threshold_mm"
        ]
    ).astype(int)

    predicted_high = (
        y_pred
        >= p[
            "training_threshold_mm"
        ]
    ).astype(int)


    pooled_rows.append(
        {
            "model":
                label,

            "MAE":
                reg["MAE"],

            "RMSE":
                reg["RMSE"],

            "R2":
                reg["R2"],

            "precision":
                precision_score(
                    actual_high,
                    predicted_high,
                    zero_division=0,
                ),

            "recall":
                recall_score(
                    actual_high,
                    predicted_high,
                    zero_division=0,
                ),

            "F1":
                f1_score(
                    actual_high,
                    predicted_high,
                    zero_division=0,
                ),

            "ROC_AUC":
                (
                    roc_auc_score(
                        actual_high,
                        y_pred,
                    )
                    if len(
                        np.unique(
                            actual_high
                        )
                    ) > 1
                    else np.nan
                ),

            "PR_AUC":
                (
                    average_precision_score(
                        actual_high,
                        y_pred,
                    )
                    if len(
                        np.unique(
                            actual_high
                        )
                    ) > 1
                    else np.nan
                ),
        }
    )


pooled = pd.DataFrame(
    pooled_rows
)


print(
    pooled.to_string(
        index=False
    )
)


# ============================================================
# SAVE
# ============================================================

folds.to_csv(
    OUT_FOLDS,
    index=False
)

summary.to_csv(
    OUT_SUMMARY,
    index=False
)

predictions.to_csv(
    OUT_PRED,
    index=False
)


print(
    "\nFold output:",
    OUT_FOLDS
)

print(
    "Summary output:",
    OUT_SUMMARY
)

print(
    "Prediction output:",
    OUT_PRED
)