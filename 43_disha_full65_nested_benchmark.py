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


BASE = Path(__file__).resolve().parent
PROC = BASE / "data" / "processed"

FEATURES = PROC / "disha_feature_universe.csv"
MASTER = PROC / "master_daily.csv"

OUT = PROC / "disha_full65_nested_benchmark.csv"
FOLD_OUT = PROC / "disha_full65_nested_folds.csv"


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
    validate="many_to_one"
)

df = df.dropna(
    subset=["depletion_mm"]
).copy()


# ============================================================
# FULL 65-FEATURE UNIVERSE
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
    dict.fromkeys(ALL_FEATURES)
)


print(
    "\nTotal candidate features:",
    len(ALL_FEATURES)
)

if len(ALL_FEATURES) != 65:

    raise RuntimeError(
        f"Expected 65 features, found "
        f"{len(ALL_FEATURES)}"
    )


# ============================================================
# TWO FEATURE SETS
# ============================================================

FEATURE_SET_62 = [
    c
    for c in ALL_FEATURES
    if c not in [
        "state_growth_stage_code",
        "state_gdd_accumulated",
        "state_days_since_cycle_onset",
    ]
]

FEATURE_SET_65 = ALL_FEATURES.copy()


print(
    "62-feature set:",
    len(FEATURE_SET_62)
)

print(
    "65-feature set:",
    len(FEATURE_SET_65)
)


# ============================================================
# DATA
# ============================================================

y = df[
    "depletion_mm"
].reset_index(drop=True)

groups = df[
    "plot_id"
].reset_index(drop=True)


X62 = df[
    FEATURE_SET_62
].reset_index(drop=True)

X65 = df[
    FEATURE_SET_65
].reset_index(drop=True)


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
        X65,
        y,
        groups=groups
    )
)


# ============================================================
# MODEL SEARCH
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


def score(
    actual,
    predicted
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
# EVALUATE ONE FEATURE SET
# ============================================================

def evaluate_feature_set(
    X,
    set_name,
):

    fold_rows = []

    pooled_predictions = np.full(
        len(y),
        np.nan
    )

    for outer_fold, (
        train_idx,
        test_idx
    ) in enumerate(
        outer_folds,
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

        y_test = y.iloc[
            test_idx
        ]

        g_train = groups.iloc[
            train_idx
        ]


        # ----------------------------------------------------
        # INNER SELECTION
        # ----------------------------------------------------

        inner_results = []

        for params in PARAMETERS:

            inner_predictions = np.full(
                len(train_idx),
                np.nan
            )

            for (
                inner_train_idx,
                inner_valid_idx
            ) in inner_cv.split(
                X_train,
                y_train,
                groups=g_train
            ):

                model = build_model(
                    params
                )

                model.fit(
                    X_train.iloc[
                        inner_train_idx
                    ],
                    y_train.iloc[
                        inner_train_idx
                    ]
                )

                inner_predictions[
                    inner_valid_idx
                ] = model.predict(
                    X_train.iloc[
                        inner_valid_idx
                    ]
                )


            inner_score = score(
                y_train,
                inner_predictions
            )

            inner_results.append(
                {
                    **params,
                    "inner_RMSE":
                        inner_score["RMSE"],
                }
            )


        inner_df = pd.DataFrame(
            inner_results
        ).sort_values(
            "inner_RMSE"
        )

        best = inner_df.iloc[0]


        best_params = {

            "n_estimators":
                int(
                    best["n_estimators"]
                ),

            "max_features":
                float(
                    best["max_features"]
                ),

            "min_samples_leaf":
                int(
                    best[
                        "min_samples_leaf"
                    ]
                ),

            "min_samples_split":
                int(
                    best[
                        "min_samples_split"
                    ]
                ),

            "max_depth":
                None
                if pd.isna(
                    best["max_depth"]
                )
                else int(
                    best["max_depth"]
                ),
        }


        # ----------------------------------------------------
        # FIT
        # ----------------------------------------------------

        model = build_model(
            best_params
        )

        model.fit(
            X_train,
            y_train
        )


        train_pred = model.predict(
            X_train
        )

        test_pred = model.predict(
            X_test
        )

        pooled_predictions[
            test_idx
        ] = test_pred


        train_score = score(
            y_train,
            train_pred
        )

        test_score = score(
            y_test,
            test_pred
        )


        fold_rows.append(
            {
                "feature_set":
                    set_name,

                "outer_fold":
                    outer_fold,

                "n_features":
                    X.shape[1],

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

                "train_MAE":
                    train_score["MAE"],

                "train_RMSE":
                    train_score["RMSE"],

                "train_R2":
                    train_score["R2"],

                "test_MAE":
                    test_score["MAE"],

                "test_RMSE":
                    test_score["RMSE"],

                "test_R2":
                    test_score["R2"],

                "RMSE_gap":
                    (
                        test_score["RMSE"]
                        - train_score["RMSE"]
                    ),

                "R2_gap":
                    (
                        train_score["R2"]
                        - test_score["R2"]
                    ),

                **{
                    f"best_{k}":
                        v
                    for k, v
                    in best_params.items()
                },
            }
        )


    pooled_score = score(
        y,
        pooled_predictions
    )

    return (
        pd.DataFrame(fold_rows),
        pooled_score,
    )


# ============================================================
# RUN BOTH
# ============================================================

print(
    "\n======================================"
)

print(
    "EVALUATING 62-FEATURE MODEL"
)

fold62, pooled62 = evaluate_feature_set(
    X62,
    "62_features"
)


print(
    "\n======================================"
)

print(
    "EVALUATING 65-FEATURE MODEL"
)

fold65, pooled65 = evaluate_feature_set(
    X65,
    "65_features"
)


# ============================================================
# COMBINE
# ============================================================

folds = pd.concat(
    [
        fold62,
        fold65,
    ],
    ignore_index=True
)


summary = (
    folds
    .groupby(
        [
            "feature_set",
            "n_features",
        ]
    )
    .agg(
        mean_test_RMSE=(
            "test_RMSE",
            "mean"
        ),

        std_test_RMSE=(
            "test_RMSE",
            "std"
        ),

        mean_test_MAE=(
            "test_MAE",
            "mean"
        ),

        mean_test_R2=(
            "test_R2",
            "mean"
        ),

        mean_train_RMSE=(
            "train_RMSE",
            "mean"
        ),

        mean_RMSE_gap=(
            "RMSE_gap",
            "mean"
        ),

        mean_R2_gap=(
            "R2_gap",
            "mean"
        ),
    )
    .reset_index()
)


print(
    "\n======================================"
)

print(
    "62 vs 65 FEATURE COMPARISON"
)

print(
    "======================================"
)

print(
    summary.to_string(
        index=False
    )
)


print(
    "\nPooled 62-feature:"
)

print(
    pooled62
)

print(
    "\nPooled 65-feature:"
)

print(
    pooled65
)


# ============================================================
# SAVE
# ============================================================

folds.to_csv(
    FOLD_OUT,
    index=False
)

summary.to_csv(
    OUT,
    index=False
)


print(
    "\nFold output:",
    FOLD_OUT
)

print(
    "Summary output:",
    OUT
)