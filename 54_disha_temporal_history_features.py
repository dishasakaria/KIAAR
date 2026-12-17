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

FEATURE_UNIVERSE = (
    PROC / "disha_feature_universe_causal.csv"
)

BASELINE_MANIFEST = (
    PROC / "disha_irrigation_baseline_features.csv"
)

OUT_FEATURES = (
    PROC / "disha_temporal_history_features.csv"
)

OUT_FOLDS = (
    PROC / "disha_temporal_history_folds.csv"
)

OUT_SUMMARY = (
    PROC / "disha_temporal_history_summary.csv"
)

OUT_PRED = (
    PROC / "disha_temporal_history_predictions.csv"
)


# ============================================================
# LOAD FROZEN 61-FEATURE BASELINE
# ============================================================

print(
    "Loading frozen irrigation baseline..."
)

manifest = pd.read_csv(
    BASELINE_MANIFEST,
    low_memory=False,
)


baseline_features = (
    manifest.loc[
        manifest["status"]
        == "APPROVED_BASELINE",
        "feature",
    ]
    .astype(str)
    .tolist()
)


if len(baseline_features) != 61:

    raise RuntimeError(
        "Expected 61 approved baseline features, "
        f"found {len(baseline_features)}"
    )


print(
    "Baseline features:",
    len(baseline_features)
)


# ============================================================
# NEW TEMPORAL FEATURES
# ============================================================

# These are intentionally NEW information.
#
# SAR change variables already exist in the 61-feature
# baseline, so they are NOT duplicated here.

HISTORY_SOURCE_FEATURES = [
    "s2_ndvi",
    "s2_lai",
    "s2_evi",
    "s2_ndre_b5",
    "s2_ndre_b6",
    "lst_mean_c",
    "thermal_stress_percentile",
]


# ============================================================
# LOAD FEATURE UNIVERSE
# ============================================================

print(
    "\nLoading causal feature universe..."
)

df = pd.read_csv(
    FEATURE_UNIVERSE,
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
# VALIDATE REQUIRED COLUMNS
# ============================================================

required = (
    baseline_features
    + HISTORY_SOURCE_FEATURES
)


missing = [
    feature
    for feature in required
    if feature not in df.columns
]


if missing:

    raise RuntimeError(
        "Required columns missing:\n"
        + "\n".join(missing)
    )


# ============================================================
# SORT BY PLOT AND DATE
# ============================================================

df = (
    df
    .sort_values(
        [
            "plot_id",
            "thermal_date",
        ]
    )
    .reset_index(
        drop=True
    )
)


# ============================================================
# BUILD STRICTLY PRIOR TEMPORAL FEATURES
# ============================================================

print(
    "\nBuilding strictly causal temporal-history features..."
)


# ------------------------------------------------------------
# Previous observation date.
# ------------------------------------------------------------

df["previous_thermal_date"] = (
    df.groupby(
        "plot_id"
    )[
        "thermal_date"
    ]
    .shift(1)
)


df["days_since_previous_observation"] = (
    df["thermal_date"]
    -
    df["previous_thermal_date"]
).dt.total_seconds() / 86400.0


# ------------------------------------------------------------
# Current minus previous observation.
# ------------------------------------------------------------

new_feature_data = {}


for source in HISTORY_SOURCE_FEATURES:

    previous = (
        df.groupby(
            "plot_id"
        )[source]
        .shift(1)
    )


    change_name = (
        f"{source}_change_previous"
    )


    rate_name = (
        f"{source}_change_per_day"
    )


    new_feature_data[
        change_name
    ] = (
        df[source]
        -
        previous
    )


    # --------------------------------------------------------
    # Rate normalizes the change by the observation gap.
    #
    # No rate is generated when the previous observation is
    # unavailable or the time gap is <= 0.
    # --------------------------------------------------------

    gap = (
        df[
            "days_since_previous_observation"
        ]
    )


    rate = (
        df[source]
        -
        previous
    ) / gap.replace(
        0,
        np.nan
    )


    new_feature_data[
        rate_name
    ] = rate


# ------------------------------------------------------------
# Add all new columns in one operation.
# This avoids pandas fragmentation warnings.
# ------------------------------------------------------------

temporal_df = pd.DataFrame(
    new_feature_data,
    index=df.index,
)


df = pd.concat(
    [
        df,
        temporal_df,
    ],
    axis=1,
)


# ------------------------------------------------------------
# Additional temporal persistence indicators.
# ------------------------------------------------------------

df["has_previous_observation"] = (
    df[
        "previous_thermal_date"
    ].notna()
    .astype(int)
)


df["previous_observation_gap_long"] = (
    df[
        "days_since_previous_observation"
    ]
    > 30
).astype(int)


# ------------------------------------------------------------
# We do NOT expose the actual previous date as a predictor.
# It is metadata only.
# ------------------------------------------------------------

TEMPORAL_FEATURES = [
    "days_since_previous_observation",
    "has_previous_observation",
    "previous_observation_gap_long",
]


for source in HISTORY_SOURCE_FEATURES:

    TEMPORAL_FEATURES.extend(
        [
            f"{source}_change_previous",
            f"{source}_change_per_day",
        ]
    )


# 3 + 7*2 = 17 new candidate temporal variables.

print(
    "New temporal features:",
    len(TEMPORAL_FEATURES)
)


# ============================================================
# TARGET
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
    columns=[
        "date"
    ]
)


# ============================================================
# YEAR
# ============================================================

df["year"] = (
    df["thermal_date"]
    .dt.year
)


# ============================================================
# TEMPORAL FEATURE QC
# ============================================================

print(
    "\n=========================================="
)

print(
    "TEMPORAL FEATURE QC"
)

print(
    "=========================================="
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
    "\nFeature availability:"
)

print(
    df[
        TEMPORAL_FEATURES
    ]
    .notna()
    .sum()
    .to_string()
)


print(
    "\nObservation gap:"
)

print(
    df[
        "days_since_previous_observation"
    ]
    .describe()
    .to_string()
)


# ------------------------------------------------------------
# Important: first observation of each plot must have no
# prior-derived features.
# ------------------------------------------------------------

first_observation_mask = (
    df.groupby(
        "plot_id"
    ).cumcount()
    == 0
)


if (
    df.loc[
        first_observation_mask,
        "has_previous_observation"
    ]
    .sum()
    != 0
):

    raise RuntimeError(
        "First plot observations incorrectly "
        "contain previous-observation history."
    )


# ============================================================
# SAVE TEMPORAL FEATURE TABLE
# ============================================================

temporal_output = df[
    [
        "plot_id",
        "thermal_date",
    ]
    + TEMPORAL_FEATURES
].copy()


temporal_output.to_csv(
    OUT_FEATURES,
    index=False
)


print(
    "\nTemporal feature output:",
    OUT_FEATURES
)


# ============================================================
# MODEL FEATURE SETS
# ============================================================

FEATURE_SETS = {

    "baseline_61":
        baseline_features,

    "baseline_plus_temporal":
        baseline_features
        + TEMPORAL_FEATURES,
}


# ============================================================
# FIXED MODEL
# ============================================================

PARAMETERS = {

    "n_estimators":
        300,

    "max_features":
        0.5,

    "min_samples_leaf":
        2,

    "min_samples_split":
        2,

    "max_depth":
        None,

    "random_state":
        42,

    "n_jobs":
        -1,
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
    # Threshold derived from training only.
    # --------------------------------------------------------

    threshold = train[
        "depletion_mm"
    ].quantile(
        0.75
    )


    for model_name, features in FEATURE_SETS.items():

        print(
            f"\nRunning: {model_name}"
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


        # ----------------------------------------------------
        # Irrigation decision metrics.
        # ----------------------------------------------------

        actual_high = (
            y_test
            >= threshold
        ).astype(int)


        predicted_high = (
            test_pred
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
                test_pred,
            )


            pr_auc = average_precision_score(
                actual_high,
                test_pred,
            )

        else:

            roc_auc = np.nan
            pr_auc = np.nan


        fold_rows.append(
            {

                "test_year":
                    test_year,

                "model":
                    model_name,

                "n_features":
                    len(features),

                "train_rows":
                    len(train),

                "test_rows":
                    len(test),

                "train_RMSE":
                    train_metrics["RMSE"],

                "test_RMSE":
                    test_metrics["RMSE"],

                "train_MAE":
                    train_metrics["MAE"],

                "test_MAE":
                    test_metrics["MAE"],

                "train_R2":
                    train_metrics["R2"],

                "test_R2":
                    test_metrics["R2"],

                "RMSE_gap":
                    (
                        test_metrics["RMSE"]
                        -
                        train_metrics["RMSE"]
                    ),

                "R2_gap":
                    (
                        train_metrics["R2"]
                        -
                        test_metrics["R2"]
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
        # Outer-test predictions.
        # ----------------------------------------------------

        for (
            (_, test_row),
            prediction,
        ) in zip(
            test.iterrows(),
            test_pred,
        ):

            prediction_rows.append(
                {

                    "test_year":
                        test_year,

                    "model":
                        model_name,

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
# BUILD RESULTS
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

        mean_R2_gap=(
            "R2_gap",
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


# ============================================================
# POOLED RESULTS
# ============================================================

pooled_rows = []


for model_name in FEATURE_SETS:

    p = predictions[
        predictions["model"]
        == model_name
    ].copy()


    y_true = p[
        "observed_depletion_mm"
    ]


    y_pred = p[
        "predicted_depletion_mm"
    ]


    regression = regression_metrics(
        y_true,
        y_pred,
    )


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
                model_name,

            "MAE":
                regression["MAE"],

            "RMSE":
                regression["RMSE"],

            "R2":
                regression["R2"],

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
                roc_auc_score(
                    actual_high,
                    y_pred,
                ),

            "PR_AUC":
                average_precision_score(
                    actual_high,
                    y_pred,
                ),
        }
    )


pooled = pd.DataFrame(
    pooled_rows
)


# ============================================================
# PRINT
# ============================================================

print(
    "\n=========================================="
)

print(
    "TEMPORAL HISTORY VALIDATION"
)

print(
    "=========================================="
)

print(
    summary.to_string(
        index=False
    )
)


print(
    "\n=========================================="
)

print(
    "POOLED FUTURE-YEAR RESULTS"
)

print(
    "=========================================="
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
    index=False,
)

summary.to_csv(
    OUT_SUMMARY,
    index=False,
)

predictions.to_csv(
    OUT_PRED,
    index=False,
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