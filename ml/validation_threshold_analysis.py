
from pathlib import Path
import json

import joblib
import pandas as pd
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

ROOT = Path(__file__).resolve().parents[1]

FEATURE_DIR = ROOT / "data" / "features"
MODEL_DIR = ROOT / "ml" / "models"
RESULT_DIR = ROOT / "ml" / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

# Load validation data
df = pd.read_csv(FEATURE_DIR / "features_val.csv")

# Load saved model
model = joblib.load(
    MODEL_DIR / "completion_logreg.joblib"
)

# Load feature columns
with open(FEATURE_DIR / "feature_columns.json", "r") as f:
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

X_val = df[feature_columns]
y_val = df["completed"].astype(int)

# Generate probabilities
probabilities = model.predict_proba(X_val)[:, 1]

print("\n========== VALIDATION THRESHOLD ANALYSIS ==========")

print("Validation records:", len(df))
print("ROC-AUC:", round(
    roc_auc_score(y_val, probabilities), 4
))

thresholds = [
    0.30, 0.35, 0.40, 0.45,
    0.50, 0.55, 0.60, 0.65
]

results = []

for threshold in thresholds:

    predictions = (
        probabilities >= threshold
    ).astype(int)

    accuracy = accuracy_score(y_val, predictions)
    precision = precision_score(
        y_val, predictions, zero_division=0
    )
    recall = recall_score(
        y_val, predictions, zero_division=0
    )
    f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    results.append({
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    })

    print(f"\nThreshold: {threshold}")
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-score:", round(f1, 4))

results_df = pd.DataFrame(results)

# Select threshold using validation F1
best_row = results_df.loc[
    results_df["f1_score"].idxmax()
]

best_threshold = float(best_row["threshold"])

results_df.to_csv(
    RESULT_DIR / "validation_threshold_analysis.csv",
    index=False
)

# Save selected threshold
settings = {
    "selected_threshold": best_threshold,
    "selection_metric": "validation_f1",
    "validation_f1": float(best_row["f1_score"])
}

with open(
    RESULT_DIR / "selected_threshold.json", "w"
) as f:
    json.dump(settings, f, indent=4)

print("\n========== SELECTED VALIDATION THRESHOLD ==========")
print("Threshold:", best_threshold)
print("Validation F1:", round(best_row["f1_score"], 4))
print("Validation accuracy:", round(best_row["accuracy"], 4))

print("\nResults saved in:", RESULT_DIR)
