
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score
)

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

FEATURE_DIR = ROOT / "data" / "features"
MODEL_DIR = ROOT / "ml" / "models"
RESULT_DIR = ROOT / "ml" / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

TEST_FILE = FEATURE_DIR / "features_test.csv"
MODEL_FILE = MODEL_DIR / "completion_logreg.joblib"

# --------------------------------------------------
# 2. LOAD TEST DATA
# --------------------------------------------------

print("\n========== LOADING TEST DATA ==========")

df = pd.read_csv(TEST_FILE)

model = joblib.load(MODEL_FILE)

with open(FEATURE_DIR / "feature_columns.json", "r") as f:
    import json
    metadata = json.load(f)

if isinstance(metadata, list):
    feature_columns = metadata
else:
    feature_columns = (
        metadata.get("feature_columns")
        or metadata.get("features")
        or metadata.get("columns")
    )

if not feature_columns:
    raise ValueError("Feature columns not found.")

X_test = df[feature_columns]
y_test = df["completed"].astype(int)

print("Test records:", len(df))
print("Features:", len(feature_columns))

# --------------------------------------------------
# 3. PREDICT PROBABILITIES
# --------------------------------------------------

print("\n========== GENERATING PROBABILITIES ==========")

probabilities = model.predict_proba(X_test)[:, 1]

auc = roc_auc_score(y_test, probabilities)

print("ROC-AUC:", round(auc, 4))

# --------------------------------------------------
# 4. TEST DIFFERENT THRESHOLDS
# --------------------------------------------------

print("\n========== THRESHOLD ANALYSIS ==========")

thresholds = [
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65
]

results = []

for threshold in thresholds:

    predictions = (
        probabilities >= threshold
    ).astype(int)

    accuracy = accuracy_score(
        y_test, predictions
    )

    precision = precision_score(
        y_test, predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test, predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test, predictions,
        zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    results.append({
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn
    })

    print(f"\nThreshold: {threshold}")

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-score:", round(f1, 4))

    print("TP:", tp)
    print("TN:", tn)
    print("FP:", fp)
    print("FN:", fn)

# --------------------------------------------------
# 5. SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

output_file = RESULT_DIR / "threshold_analysis.csv"

results_df.to_csv(
    output_file,
    index=False
)

# --------------------------------------------------
# 6. FIND BEST THRESHOLD BY F1
# --------------------------------------------------

best_row = results_df.loc[
    results_df["f1_score"].idxmax()
]

print("\n========== BEST THRESHOLD BY F1 ==========")

print("Threshold:", best_row["threshold"])
print("Accuracy:", round(best_row["accuracy"], 4))
print("Precision:", round(best_row["precision"], 4))
print("Recall:", round(best_row["recall"], 4))
print("F1-score:", round(best_row["f1_score"], 4))

print("\nResults saved to:")
print(output_file)

print("\nThreshold analysis completed successfully.")
