from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.pipeline import Pipeline


BASE = Path(__file__).resolve().parent
PROC = BASE / "data" / "processed"

FEATURES = PROC / "disha_feature_universe_causal.csv"
CHIRPS = PROC / "disha_chirps_features.csv"

OUT_FOLDS = PROC / "disha_chirps_incremental_folds.csv"
OUT_SUMMARY = PROC / "disha_chirps_incremental_summary.csv"
OUT_PRED = PROC / "disha_chirps_incremental_predictions.csv"


# ============================================================
# EXISTING 62-FEATURE BASELINE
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
        x
        for group in FEATURE_GROUPS.values()
        for x in group
    )
)

CHIRPS_FEATURES = [
    "chirps_precip_sum_3d",
    "chirps_precip_sum_7d",
    "chirps_precip_sum_14d",
    "chirps_precip_sum_30d",
    "chirps_precip_days_7d",
    "chirps_max_daily_precip_7d",
    "chirps_days_since_rain",
    "chirps_consecutive_dry_days",
]


assert len(BASELINE_FEATURES) == 62


# ============================================================
# LOAD
# ============================================================

print("Loading causal feature universe...")

df = pd.read_csv(
    FEATURES,
    low_memory=False,
)

print(
    "Feature rows:",
    len(df),
)

print(
    "Feature plots:",
    df["plot_id"].nunique(),
)


print("\nLoading CHIRPS features...")

chirps = pd.read_csv(
    CHIRPS,
    low_memory=False,
)

df["plot_id"] = (
    df["plot_id"]
    .astype(str)
    .str.strip()
)

chirps["plot_id"] = (
    chirps["plot_id"]
    .astype(str)
    .str.strip()
)

df["thermal_date"] = pd.to_datetime(
    df["thermal_date"],
    errors="coerce",
)

chirps["thermal_date"] = pd.to_datetime(
    chirps["thermal_date"],
    errors="coerce",
)


# ============================================================
# TARGET
# ============================================================

if "depletion_mm" not in df.columns:

    # Recover target from master daily table.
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

else:

    df["depletion_mm"] = pd.to_numeric(
        df["depletion_mm"],
        errors="coerce",
    )


# ============================================================
# MERGE CHIRPS
# ============================================================

print("\nMerging CHIRPS...")

chirps_keep = [
    "plot_id",
    "thermal_date",
] + CHIRPS_FEATURES

chirps_keep = [
    c
    for c in chirps_keep
    if c in chirps.columns
]

chirps_small = (
    chirps[
        chirps_keep
    ]
    .drop_duplicates(
        [
            "plot_id",
            "thermal_date",
        ]
    )
)

df = df.merge(
    chirps_small,
    on=[
        "plot_id",
        "thermal_date",
    ],
    how="left",
    validate="one_to_one",
)


# ============================================================
# VALIDATION
# ============================================================

print(
    "\n=========================================="
)

print(
    "CHIRPS MERGE VALIDATION"
)

print(
    "=========================================="
)

print(
    "Rows:",
    len(df),
)

print(
    "Plots:",
    df["plot_id"].nunique(),
)

print(
    "Target valid:",
    df["depletion_mm"].notna().sum(),
)

print(
    "\nCHIRPS availability:"
)

print(
    df[
        CHIRPS_FEATURES
    ]
    .notna()
    .sum()
    .to_string()
)


# ============================================================
# TIME VARIABLE
# ============================================================

df["year"] = (
    df["thermal_date"]
    .dt.year
)


# ============================================================
# MODELS
# ============================================================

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
                "model",
                RandomForestRegressor(
                    **PARAMETERS
                ),
            ),
        ]
    )


def metrics(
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
# FUTURE-YEAR FOLDS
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

    train_mask = (
        df["year"] < test_year
    )

    test_mask = (
        df["year"] == test_year
    )

    train = df[
        train_mask
    ].copy()

    test = df[
        test_mask
    ].copy()

    train = train[
        train["depletion_mm"].notna()
    ]

    test = test[
        test["depletion_mm"].notna()
    ]

    print(
        "Training rows:",
        len(train),
    )

    print(
        "Testing rows:",
        len(test),
    )

    # --------------------------------------------------------
    # Threshold is derived from TRAINING DATA ONLY.
    # --------------------------------------------------------

    threshold = train[
        "depletion_mm"
    ].quantile(
        0.75
    )

    for label, features in [

        (
            "causal_62",
            BASELINE_FEATURES,
        ),

        (
            "causal_62_plus_CHIRPS",
            BASELINE_FEATURES
            + CHIRPS_FEATURES,
        ),

    ]:

        print(
            f"\nRunning {label}..."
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

        reg = metrics(
            y_test,
            pred_test,
        )

        train_reg = metrics(
            y_train,
            pred_train,
        )


        y_true_high = (
            y_test
            >= threshold
        ).astype(int)

        y_score = pred_test

        y_pred_high = (
            pred_test
            >= threshold
        ).astype(int)


        precision = precision_score(
            y_true_high,
            y_pred_high,
            zero_division=0,
        )

        recall = recall_score(
            y_true_high,
            y_pred_high,
            zero_division=0,
        )

        f1 = f1_score(
            y_true_high,
            y_pred_high,
            zero_division=0,
        )


        if len(
            np.unique(y_true_high)
        ) > 1:

            roc_auc = roc_auc_score(
                y_true_high,
                y_score,
            )

            pr_auc = average_precision_score(
                y_true_high,
                y_score,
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
                    reg["RMSE"],

                "train_MAE":
                    train_reg["MAE"],

                "test_MAE":
                    reg["MAE"],

                "train_R2":
                    train_reg["R2"],

                "test_R2":
                    reg["R2"],

                "RMSE_gap":
                    reg["RMSE"]
                    -
                    train_reg["RMSE"],

                "R2_gap":
                    train_reg["R2"]
                    -
                    reg["R2"],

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


        for i, (
            (_, test_row),
            prediction
        ) in enumerate(
            zip(
                test.iterrows(),
                pred_test,
            )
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


print(
    "\n=========================================="
)

print(
    "CHIRPS INCREMENTAL COMPARISON"
)

print(
    "=========================================="
)

summary = (
    folds
    .groupby("model")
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
    summary.to_string(
        index=False
    )
)


# ------------------------------------------------------------
# Pooled metrics
# ------------------------------------------------------------

for label in [
    "causal_62",
    "causal_62_plus_CHIRPS",
]:

    p = predictions[
        predictions["model"]
        == label
    ]

    pooled = metrics(
        p["observed_depletion_mm"],
        p["predicted_depletion_mm"],
    )

    print(
        f"\nPooled {label}:"
    )

    print(
        pooled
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