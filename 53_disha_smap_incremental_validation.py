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

SMAP = (
    PROC / "disha_smap_features.csv"
)

OUT_FOLDS = (
    PROC / "disha_smap_incremental_folds.csv"
)

OUT_SUMMARY = (
    PROC / "disha_smap_incremental_summary.csv"
)

OUT_PRED = (
    PROC / "disha_smap_incremental_predictions.csv"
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
        "Expected exactly 61 approved baseline "
        f"features, found {len(baseline_features)}"
    )


print(
    "Baseline features:",
    len(baseline_features)
)


# ============================================================
# SMAP FEATURE BLOCKS
# ============================================================

# ------------------------------------------------------------
# SMAP STATE
# ------------------------------------------------------------

SMAP_STATE = [

    "smap_surface_sm_latest",

    "smap_rootzone_sm_latest",

    "smap_surface_wetness_latest",

    "smap_rootzone_wetness_latest",
]


# ------------------------------------------------------------
# SMAP DYNAMICS
# ------------------------------------------------------------

SMAP_DYNAMICS = [

    "smap_surface_sm_change_1d",

    "smap_surface_sm_change_3d",

    "smap_surface_sm_change_7d",

    "smap_rootzone_sm_change_3d",

    "smap_rootzone_sm_change_7d",

    "smap_surface_sm_mean_3d",

    "smap_surface_sm_mean_7d",

    "smap_rootzone_sm_mean_3d",

    "smap_rootzone_sm_mean_7d",

]


# ------------------------------------------------------------
# Freshness and observation counts are QC variables for now.
# Do NOT add them automatically to the predictive model.
# ------------------------------------------------------------

SMAP_QC = [

    "smap_valid_observations_24h",

    "smap_valid_observations_72h",

    "smap_valid_observations_7d",

    "smap_hours_since_latest",
]


FEATURE_SETS = {

    "baseline_61":

        baseline_features,

    "baseline_plus_SMAP_state":

        baseline_features
        + SMAP_STATE,

    "baseline_plus_SMAP_dynamics":

        baseline_features
        + SMAP_DYNAMICS,

    "baseline_plus_SMAP_state_dynamics":

        baseline_features
        + SMAP_STATE
        + SMAP_DYNAMICS,
}


# ============================================================
# LOAD BASE FEATURE UNIVERSE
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
# LOAD TARGET
# ============================================================

print(
    "Loading depletion target..."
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


df["year"] = (
    df["thermal_date"]
    .dt.year
)


print(
    "Feature rows:",
    len(df)
)

print(
    "Plots:",
    df["plot_id"].nunique()
)

print(
    "Target valid:",
    df["depletion_mm"].notna().sum()
)


# ============================================================
# LOAD SMAP
# ============================================================

print(
    "\nLoading SMAP features..."
)

smap = pd.read_csv(
    SMAP,
    low_memory=False,
)


smap["plot_id"] = (
    smap["plot_id"]
    .astype(str)
    .str.strip()
)


smap["thermal_date"] = pd.to_datetime(
    smap["thermal_date"],
    errors="coerce",
)


all_smap_features = (
    SMAP_STATE
    + SMAP_DYNAMICS
    + SMAP_QC
)


missing_smap = [
    feature
    for feature in all_smap_features
    if feature not in smap.columns
]


if missing_smap:

    raise RuntimeError(
        "Missing SMAP columns:\n"
        + "\n".join(missing_smap)
    )


smap_keep = [
    "plot_id",
    "thermal_date",
] + all_smap_features


smap = (
    smap[
        smap_keep
    ]
    .drop_duplicates(
        [
            "plot_id",
            "thermal_date",
        ]
    )
)


# ============================================================
# MERGE SMAP
# ============================================================

print(
    "\nMerging SMAP..."
)

before_rows = len(df)


df = df.merge(
    smap,
    on=[
        "plot_id",
        "thermal_date",
    ],
    how="left",
    validate="one_to_one",
)


if len(df) != before_rows:

    raise RuntimeError(
        "SMAP merge changed the number of rows."
    )


print(
    "Rows after merge:",
    len(df)
)


print(
    "\nSMAP availability:"
)

print(
    df[
        all_smap_features
    ]
    .notna()
    .sum()
    .to_string()
)


# ============================================================
# VALIDATE EVERY BASELINE FEATURE
# ============================================================

missing_baseline = [
    feature
    for feature in baseline_features
    if feature not in df.columns
]


if missing_baseline:

    raise RuntimeError(
        "Baseline features missing from merged table:\n"
        + "\n".join(missing_baseline)
    )


# ============================================================
# FIXED RANDOM FOREST
# ============================================================

# No tuning in this experiment.
# We are testing the incremental information value of SMAP.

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
    # Training-derived decision threshold.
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


        pred_train = model.predict(
            X_train
        )


        pred_test = model.predict(
            X_test
        )


        train_metrics = regression_metrics(
            y_train,
            pred_train,
        )


        test_metrics = regression_metrics(
            y_test,
            pred_test,
        )


        # ----------------------------------------------------
        # Irrigation decision metrics.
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
            ) > 1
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
        # Save outer-test predictions.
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
# DATAFRAMES
# ============================================================

folds = pd.DataFrame(
    fold_rows
)


predictions = pd.DataFrame(
    prediction_rows
)


# ============================================================
# SUMMARY
# ============================================================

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
# POOLED FUTURE-YEAR RESULTS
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


    reg = regression_metrics(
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
# PRINT RESULTS
# ============================================================

print(
    "\n=========================================="
)

print(
    "SMAP INCREMENTAL VALIDATION"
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