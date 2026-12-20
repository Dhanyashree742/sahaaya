
"""Activity completion prediction service for SAHAAYA."""

import json
from pathlib import Path

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "ml" / "models" / "completion_logreg.joblib"
DATA_PATH = ROOT / "data" / "features" / "features_test.csv"
FEATURE_PATH = ROOT / "data" / "features" / "feature_columns.json"
THRESHOLD_PATH = ROOT / "ml" / "results" / "selected_threshold.json"


def predict_activity_completion(row_index):
    """Predict completion probability for one prepared test record."""

    if not isinstance(row_index, int) or isinstance(row_index, bool):
        raise ValueError("Invalid record number.")

    # Load model configuration
    with open(FEATURE_PATH, "r", encoding="utf-8") as file:
        feature_config = json.load(file)

    with open(THRESHOLD_PATH, "r", encoding="utf-8") as file:
        threshold_config = json.load(file)

    feature_columns = feature_config["features"]
    threshold = float(threshold_config["selected_threshold"])

    # Load prepared test data
    df = pd.read_csv(DATA_PATH)

    if row_index < 0 or row_index >= len(df):
        raise ValueError("Record number is outside the available dataset.")

    # Select only the model input features.
    # The actual 'completed' target is deliberately excluded.
    selected_record = df.iloc[[row_index]]
    input_data = selected_record[feature_columns]

    # Load trained Logistic Regression pipeline
    model = joblib.load(MODEL_PATH)

    # Calculate completion probability
    probability = float(model.predict_proba(input_data)[0][1])

    prediction = (
        "Likely to complete"
        if probability >= threshold
        else "May need support"
    )

    return {
        "record_number": row_index,
        "user_id": int(selected_record.iloc[0]["user_id"]),
        "date": str(selected_record.iloc[0]["date"]),
        "activity_id": str(selected_record.iloc[0]["activity_id"]),
        "probability": round(probability * 100, 2),
        "prediction": prediction,
        "threshold": threshold
    }
