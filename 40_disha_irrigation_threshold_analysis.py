from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)


# ============================================================
# PATHS
# ============================================================

BASE = Path(__file__).resolve().parent
PROC = BASE / "data" / "processed"

INPUT = (
    PROC
    / "disha_irrigation_decision_predictions.csv"
)

OUT = (
    PROC
    / "disha_irrigation_threshold_analysis.csv"
)


# ============================================================
# LOAD
# ============================================================

print("Loading outer-test predictions...")

df = pd.read_csv(
    INPUT,
    low_memory=False
)

print(
    "Rows:",
    len(df)
)


# ============================================================
# BASIC VALIDATION
# ============================================================

required = [
    "observed_depletion_mm",
    "predicted_depletion_mm",
    "outer_fold",
]

missing = [
    c for c in required
    if c not in df.columns
]

if missing:

    raise RuntimeError(
        f"Missing required columns: {missing}"
    )


df["observed_depletion_mm"] = pd.to_numeric(
    df["observed_depletion_mm"],
    errors="coerce"
)

df["predicted_depletion_mm"] = pd.to_numeric(
    df["predicted_depletion_mm"],
    errors="coerce"
)

df = df.dropna(
    subset=[
        "observed_depletion_mm",
        "predicted_depletion_mm",
    ]
).copy()


# ============================================================
# THRESHOLDS
# ============================================================

quantiles = [
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
]

# We calculate threshold from pooled predictions only for
# exploratory operating-characteristic analysis.
# It is NOT used as a final deployment threshold yet.

thresholds = [
    float(
        df["observed_depletion_mm"]
        .quantile(q)
    )
    for q in quantiles
]


# ============================================================
# ANALYSIS
# ============================================================

rows = []

for q, threshold in zip(
    quantiles,
    thresholds,
):

    observed_high = (
        df["observed_depletion_mm"]
        >= threshold
    ).astype(int)

    predicted_high = (
        df["predicted_depletion_mm"]
        >= threshold
    ).astype(int)

    precision = precision_score(
        observed_high,
        predicted_high,
        zero_division=0,
    )

    recall = recall_score(
        observed_high,
        predicted_high,
        zero_division=0,
    )

    f1 = f1_score(
        observed_high,
        predicted_high,
        zero_division=0,
    )

    tn, fp, fn, tp = confusion_matrix(
        observed_high,
        predicted_high,
        labels=[
            0,
            1,
        ],
    ).ravel()

    rows.append(
        {
            "quantile":
                q,

            "threshold_mm":
                threshold,

            "precision":
                precision,

            "recall":
                recall,

            "F1":
                f1,

            "TN":
                tn,

            "FP":
                fp,

            "FN":
                fn,

            "TP":
                tp,

            "alert_rate":
                predicted_high.mean(),

            "actual_high_rate":
                observed_high.mean(),
        }
    )


result = pd.DataFrame(
    rows
)


# ============================================================
# REPORT
# ============================================================

print(
    "\n============================================"
)

print(
    "IRRIGATION THRESHOLD ANALYSIS"
)

print(
    "============================================"
)

print(
    result.to_string(
        index=False
    )
)


# ============================================================
# BEST F1
# ============================================================

best_f1 = result.iloc[
    result["F1"].argmax()
]

print(
    "\n=== BEST F1 THRESHOLD ==="
)

print(
    best_f1.to_string()
)


# ============================================================
# HIGH-RECALL OPTIONS
# ============================================================

print(
    "\n=== THRESHOLDS WITH RECALL >= 0.70 ==="
)

high_recall = result[
    result["recall"] >= 0.70
]

if len(high_recall):

    print(
        high_recall.to_string(
            index=False
        )
    )

else:

    print(
        "No tested threshold reaches recall >= 0.70."
    )


# ============================================================
# HIGH-PRECISION OPTIONS
# ============================================================

print(
    "\n=== THRESHOLDS WITH PRECISION >= 0.75 ==="
)

high_precision = result[
    result["precision"] >= 0.75
]

if len(high_precision):

    print(
        high_precision.to_string(
            index=False
        )
    )

else:

    print(
        "No tested threshold reaches precision >= 0.75."
    )


# ============================================================
# SAVE
# ============================================================

result.to_csv(
    OUT,
    index=False
)

print(
    "\nOutput:",
    OUT
)