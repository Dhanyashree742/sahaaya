
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

warnings.filterwarnings("ignore")

# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

FEATURE_DIR = ROOT / "data" / "features"
MODEL_DIR = ROOT / "ml" / "models"
RESULT_DIR = ROOT / "ml" / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

TEST_FILE = FEATURE_DIR / "features_test.csv"

LOGREG_FILE = MODEL_DIR / "completion_logreg.joblib"
RF_FILE = MODEL_DIR / "completion_rf.joblib"

TARGET = "completed"
THRESHOLD = 0.5

# --------------------------------------------------
# 2. LOAD TEST DATA AND MODELS
# --------------------------------------------------

print("\n========== LOADING TEST DATA ==========")

df = pd.read_csv(TEST_FILE)

logreg = joblib.load(LOGREG_FILE)
rf = joblib.load(RF_FILE)

with open(FEATURE_DIR / "feature_columns.json", "r") as f:
    metadata = json.load(f)

# Support either a list or a dictionary containing
# the feature-column list.
if isinstance(metadata, list):
    feature_columns = metadata
elif isinstance(metadata, dict):
    feature_columns = (
        metadata.get("feature_columns")
        or metadata.get("features")
        or metadata.get("columns")
    )
else:
    raise ValueError("Unexpected feature_columns.json format.")

if not feature_columns:
    raise ValueError("Could not find feature columns in metadata.")

missing = [c for c in feature_columns if c not in df.columns]

if missing:
    raise ValueError(f"Missing model features: {missing}")

X_test = df[feature_columns]
y_test = df[TARGET].astype(int)

print("Test rows:", len(df))
print("Features:", len(feature_columns))

# --------------------------------------------------
# 3. GENERATE PREDICTIONS
# --------------------------------------------------

print("\n========== GENERATING PREDICTIONS ==========")

logreg_prob = logreg.predict_proba(X_test)[:, 1]
rf_prob = rf.predict_proba(X_test)[:, 1]

logreg_pred = (logreg_prob >= THRESHOLD).astype(int)
rf_pred = (rf_prob >= THRESHOLD).astype(int)

df["logreg_probability"] = logreg_prob
df["logreg_prediction"] = logreg_pred

df["rf_probability"] = rf_prob
df["rf_prediction"] = rf_pred

# --------------------------------------------------
# 4. METRIC CALCULATION FUNCTION
# --------------------------------------------------

def calculate_metrics(y_true, y_pred, probabilities):
    if len(y_true) == 0:
        return None

    auc = np.nan

    if len(np.unique(y_true)) == 2:
        auc = roc_auc_score(y_true, probabilities)

    return {
        "rows": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "auc": auc
    }


def print_metrics(name, metrics):
    print(f"\n{name}")

    if metrics is None:
        print("No records available.")
        return

    for key, value in metrics.items():
        if isinstance(value, (float, np.floating)):
            print(f"{key}: {value:.3f}")
        else:
            print(f"{key}: {value}")


# --------------------------------------------------
# 5. OVERALL TEST PERFORMANCE
# --------------------------------------------------

print("\n========== OVERALL TEST PERFORMANCE ==========")

overall_results = []

for model_name, predictions, probabilities in [
    ("Logistic Regression", logreg_pred, logreg_prob),
    ("Random Forest", rf_pred, rf_prob)
]:
    metrics = calculate_metrics(
        y_test, predictions, probabilities
    )

    print_metrics(model_name, metrics)

    overall_results.append({
        "model": model_name,
        **metrics
    })

pd.DataFrame(overall_results).to_csv(
    RESULT_DIR / "overall_test_performance.csv",
    index=False
)

# --------------------------------------------------
# 6. USER-WISE PERFORMANCE
# --------------------------------------------------

print("\n========== USER-WISE PERFORMANCE ==========")

user_results = []

for user_id, group in df.groupby("user_id"):

    actual = group[TARGET].astype(int)

    for model_name, pred_col, prob_col in [
        (
            "Logistic Regression",
            "logreg_prediction",
            "logreg_probability"
        ),
        (
            "Random Forest",
            "rf_prediction",
            "rf_probability"
        )
    ]:
        metrics = calculate_metrics(
            actual,
            group[pred_col],
            group[prob_col]
        )

        if metrics is not None:
            user_results.append({
                "user_id": user_id,
                "model": model_name,
                **metrics
            })

user_df = pd.DataFrame(user_results)

user_df.to_csv(
    RESULT_DIR / "user_wise_performance.csv",
    index=False
)

for model_name in ["Logistic Regression", "Random Forest"]:

    subset = user_df[user_df["model"] == model_name]

    print(f"\n{model_name}")
    print("Users:", len(subset))
    print("Average F1:", round(subset["f1"].mean(), 3))
    print("Minimum F1:", round(subset["f1"].min(), 3))
    print("Maximum F1:", round(subset["f1"].max(), 3))

# --------------------------------------------------
# 7. CATEGORY LABEL EXTRACTION
# --------------------------------------------------

def get_category_labels(data):

    category_cols = [
        col for col in data.columns
        if col.startswith("cat_")
    ]

    if not category_cols:
        return None

    values = data[category_cols].to_numpy()

    labels = []

    for row in values:

        if row.max() == 0:
            labels.append("Unknown")
        else:
            index = row.argmax()

            labels.append(
                category_cols[index].replace("cat_", "", 1)
            )

    return pd.Series(labels, index=data.index)


df["category_label"] = get_category_labels(df)

# --------------------------------------------------
# 8. CATEGORY-WISE PERFORMANCE
# --------------------------------------------------

print("\n========== CATEGORY-WISE PERFORMANCE ==========")

category_results = []

if df["category_label"].notna().any():

    for category, group in df.groupby("category_label"):

        print(f"\nCategory: {category}")

        for model_name, pred_col, prob_col in [
            (
                "Logistic Regression",
                "logreg_prediction",
                "logreg_probability"
            ),
            (
                "Random Forest",
                "rf_prediction",
                "rf_probability"
            )
        ]:
            metrics = calculate_metrics(
                group[TARGET].astype(int),
                group[pred_col],
                group[prob_col]
            )

            print_metrics(model_name, metrics)

            if metrics is not None:
                category_results.append({
                    "category": category,
                    "model": model_name,
                    **metrics
                })

else:
    print("Category columns not available. Skipped.")

pd.DataFrame(category_results).to_csv(
    RESULT_DIR / "category_wise_performance.csv",
    index=False
)

# --------------------------------------------------
# 9. TIME-SLOT PERFORMANCE
# --------------------------------------------------

print("\n========== TIME-SLOT PERFORMANCE ==========")

def get_time_slot(row):

    if row.get("slot_morning", 0) == 1:
        return "morning"

    if row.get("slot_afternoon", 0) == 1:
        return "afternoon"

    if row.get("slot_evening", 0) == 1:
        return "evening"

    return "unknown"


df["time_slot"] = df.apply(get_time_slot, axis=1)

time_results = []

for time_slot, group in df.groupby("time_slot"):

    print(f"\nTime slot: {time_slot}")

    for model_name, pred_col, prob_col in [
        (
            "Logistic Regression",
            "logreg_prediction",
            "logreg_probability"
        ),
        (
            "Random Forest",
            "rf_prediction",
            "rf_probability"
        )
    ]:
        metrics = calculate_metrics(
            group[TARGET].astype(int),
            group[pred_col],
            group[prob_col]
        )

        print_metrics(model_name, metrics)

        if metrics is not None:
            time_results.append({
                "time_slot": time_slot,
                "model": model_name,
                **metrics
            })

pd.DataFrame(time_results).to_csv(
    RESULT_DIR / "time_slot_performance.csv",
    index=False
)

# --------------------------------------------------
# 10. FALSE POSITIVE AND FALSE NEGATIVE ANALYSIS
# --------------------------------------------------

print("\n========== PREDICTION ERROR ANALYSIS ==========")

error_results = []

for model_name, pred_col in [
    ("Logistic Regression", "logreg_prediction"),
    ("Random Forest", "rf_prediction")
]:

    actual = df[TARGET].astype(int)
    predicted = df[pred_col].astype(int)

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    ).ravel()

    print(f"\n{model_name}")
    print("True Positives:", tp)
    print("True Negatives:", tn)
    print("False Positives:", fp)
    print("False Negatives:", fn)

    error_results.append({
        "model": model_name,
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn
    })

    # Save individual incorrect predictions
    errors = df[predicted != actual].copy()

    errors["actual_status"] = np.where(
        errors[TARGET] == 1,
        "Completed",
        "Not Completed"
    )

    errors["predicted_status"] = np.where(
        errors[pred_col] == 1,
        "Predicted Completed",
        "Predicted Not Completed"
    )

    errors["error_type"] = np.where(
        errors[pred_col] == 1,
        "False Positive",
        "False Negative"
    )

    errors.to_csv(
        RESULT_DIR /
        f"{model_name.lower().replace(' ', '_')}_errors.csv",
        index=False
    )

pd.DataFrame(error_results).to_csv(
    RESULT_DIR / "prediction_error_summary.csv",
    index=False
)

# --------------------------------------------------
# 11. OFFLINE ACTIVITY RANKING EVALUATION
# --------------------------------------------------

print("\n========== OFFLINE ACTIVITY RANKING ==========")

ranking_results = []

if "date" in df.columns and "activity_id" in df.columns:

    for model_name, prob_col in [
        ("Logistic Regression", "logreg_probability"),
        ("Random Forest", "rf_probability")
    ]:

        top1_rates = []
        top3_rates = []

        for (user_id, date), group in df.groupby(
            ["user_id", "date"]
        ):

            ranked = group.sort_values(
                prob_col,
                ascending=False
            )

            top1 = ranked.head(1)
            top3 = ranked.head(3)

            top1_rates.append(
                top1[TARGET].mean()
            )

            top3_rates.append(
                top3[TARGET].mean()
            )

        top1_rate = np.mean(top1_rates)
        top3_rate = np.mean(top3_rates)

        print(f"\n{model_name}")
        print("User-date groups:", len(top1_rates))
        print("Top-1 completion rate:", round(top1_rate, 3))
        print("Top-3 completion rate:", round(top3_rate, 3))

        ranking_results.append({
            "model": model_name,
            "groups": len(top1_rates),
            "top1_completion_rate": top1_rate,
            "top3_completion_rate": top3_rate
        })

else:
    print("Date or activity ID column missing. Skipped.")

pd.DataFrame(ranking_results).to_csv(
    RESULT_DIR / "offline_activity_ranking.csv",
    index=False
)

# --------------------------------------------------
# 12. FINAL SUMMARY
# --------------------------------------------------

print("\n========== EVALUATION COMPLETED ==========")

print("\nResults saved in:")
print(RESULT_DIR)

print("\nGenerated files:")

for file in sorted(RESULT_DIR.glob("*.csv")):
    print("-", file.name)

print("\nEvaluation completed successfully.")
