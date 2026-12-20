
from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]

FEATURE_DIR = ROOT / "data" / "features"
MODEL_DIR = ROOT / "ml" / "models"
RESULT_DIR = ROOT / "ml" / "results"

# Load selected threshold
with open(RESULT_DIR / "selected_threshold.json", "r") as f:
    settings = json.load(f)

threshold = settings["selected_threshold"]

# Load test dataset
df = pd.read_csv(FEATURE_DIR / "features_test.csv")

# Load model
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

X_test = df[feature_columns]
y_test = df["completed"].astype(int)

# Predict
probabilities = model.predict_proba(X_test)[:, 1]

predictions = (probabilities >= threshold).astype(int)

# Calculate metrics
accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test, predictions, zero_division=0
)

recall = recall_score(
    y_test, predictions, zero_division=0
)

f1 = f1_score(
    y_test, predictions, zero_division=0
)

auc = roc_auc_score(y_test, probabilities)

tn, fp, fn, tp = confusion_matrix(
    y_test, predictions, labels=[0, 1]
).ravel()

print("\n========== FINAL TEST EVALUATION ==========")

print("Model: Logistic Regression")
print("Selected threshold:", threshold)
print("Test records:", len(df))

print("\nPerformance Metrics")
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1-score:", round(f1, 4))
print("ROC-AUC:", round(auc, 4))

print("\nConfusion Matrix")
print("True Positives:", tp)
print("True Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)

# Save final results
results = pd.DataFrame([{
    "model": "Logistic Regression",
    "threshold": threshold,
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
    "roc_auc": auc,
    "true_positive": tp,
    "true_negative": tn,
    "false_positive": fp,
    "false_negative": fn
}])

output_file = RESULT_DIR / "final_test_evaluation.csv"

results.to_csv(output_file, index=False)

print("\nFinal results saved to:")
print(output_file)

print("\nFinal test evaluation completed.")
