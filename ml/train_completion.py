
"""Module 2 - Activity Completion Prediction.

Steps:
1. Train models on days 1-90.
2. Select the best settings using validation data (days 91-120).
3. Evaluate selected models on untouched test data (days 121-180).
4. Save evaluation results and trained models.

Run from the project root:
    py ml/train_completion.py
"""

import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# 1. PROJECT PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

FEAT = ROOT / "data" / "features"
MODELS = ROOT / "ml" / "models"
RESULTS = ROOT / "ml" / "results"

MODELS.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

SEED = 42
THRESHOLD = 0.5


# --------------------------------------------------
# 2. METRIC CALCULATION
# --------------------------------------------------

def scores(y, pred, proba):
    """Calculate classification performance metrics."""

    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "auc": roc_auc_score(y, proba)
    }


def evaluate(model, X, y):
    """Evaluate a model using predicted probabilities."""

    probabilities = model.predict_proba(X)[:, 1]

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    return scores(y, predictions, probabilities)


# --------------------------------------------------
# 3. LOAD AND VALIDATE FEATURE DATA
# --------------------------------------------------

def load_data():

    metadata_path = FEAT / "feature_columns.json"

    train_path = FEAT / "features_train.csv"
    val_path = FEAT / "features_val.csv"
    test_path = FEAT / "features_test.csv"

    required_files = [
        metadata_path,
        train_path,
        val_path,
        test_path
    ]

    for file in required_files:
        if not file.exists():
            raise FileNotFoundError(
                f"Required file not found: {file}"
            )

    with open(metadata_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    cols = meta["features"]
    target = meta["target"]

    tr = pd.read_csv(train_path)
    va = pd.read_csv(val_path)
    te = pd.read_csv(test_path)

    # Check whether all required columns exist.
    required_columns = cols + [target]

    for name, df in [
        ("Training", tr),
        ("Validation", va),
        ("Testing", te)
    ]:

        missing = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing:
            raise ValueError(
                f"{name} dataset is missing columns: {missing}"
            )

        if df.empty:
            raise ValueError(
                f"{name} dataset is empty."
            )

        if df[required_columns].isnull().any().any():
            raise ValueError(
                f"{name} dataset contains missing feature or target values."
            )

        if not set(df[target].unique()).issubset({0, 1}):
            raise ValueError(
                f"{name} target must contain only 0 and 1."
            )

        if df[target].nunique() < 2:
            raise ValueError(
                f"{name} dataset must contain both target classes."
            )

    Xtr, ytr = tr[cols], tr[target]
    Xva, yva = va[cols], va[target]
    Xte, yte = te[cols], te[target]

    print("\nDATASET INFORMATION")
    print("-" * 45)

    print(f"Training rows   : {len(tr)}")
    print(f"Validation rows : {len(va)}")
    print(f"Testing rows    : {len(te)}")
    print(f"Features        : {len(cols)}")
    print(f"Target          : {target}")

    print(
        f"\nValidation starts: {meta['val_start']}"
    )
    print(
        f"Test starts      : {meta['test_start']}"
    )

    return cols, target, Xtr, ytr, Xva, yva, Xte, yte


# --------------------------------------------------
# 4. DEFINE CANDIDATE MODELS
# --------------------------------------------------

def get_candidates():

    candidates = {

        "Logistic Regression": [
            (
                {"C": c},
                make_pipeline(
                    StandardScaler(),
                    LogisticRegression(
                        C=c,
                        max_iter=1000,
                        random_state=SEED
                    )
                )
            )
            for c in (0.1, 1, 10)
        ],

        "Random Forest": [
            (
                {"min_samples_leaf": m},
                RandomForestClassifier(
                    n_estimators=200,
                    min_samples_leaf=m,
                    random_state=SEED,
                    n_jobs=-1
                )
            )
            for m in (1, 5, 20)
        ]
    }

    return candidates


# --------------------------------------------------
# 5. TRAIN AND SELECT MODELS
# --------------------------------------------------

def train_models(Xtr, ytr, Xva, yva):

    candidates = get_candidates()

    rows = []
    best_models = {}
    chosen = {}

    for name, options in candidates.items():

        best = None

        print(f"\n{name}")
        print("-" * 45)

        for params, model in options:

            # Train using training data only.
            model.fit(Xtr, ytr)

            # Select settings using validation AUC.
            validation_metrics = evaluate(
                model, Xva, yva
            )

            auc = validation_metrics["auc"]

            print(
                f"Settings: {params} | "
                f"Validation AUC: {auc:.3f}"
            )

            if best is None or auc > best[0]:

                best = (
                    auc,
                    params,
                    model
                )

        _, best_params, best_model = best

        chosen[name] = best_params
        best_models[name] = best_model

        print(f"Selected settings: {best_params}")

    return best_models, chosen


# --------------------------------------------------
# 6. RULE-BASED BASELINE
# --------------------------------------------------

def add_rule_baseline(
    rows, Xva, yva, Xte, yte
):

    rule_va = Xva["slot_match_pref"]
    rule_te = Xte["slot_match_pref"]

    rows.append({
        "model": "Rule baseline (preferred time)",
        "split": "validation",
        **scores(yva, rule_va, rule_va)
    })

    rows.append({
        "model": "Rule baseline (preferred time)",
        "split": "test",
        **scores(yte, rule_te, rule_te)
    })


# --------------------------------------------------
# 7. EVALUATE SELECTED MODELS
# --------------------------------------------------

def evaluate_models(
    best_models, Xva, yva, Xte, yte
):

    rows = []

    for name, model in best_models.items():

        rows.append({
            "model": name,
            "split": "validation",
            **evaluate(model, Xva, yva)
        })

        rows.append({
            "model": name,
            "split": "test",
            **evaluate(model, Xte, yte)
        })

    return rows


# --------------------------------------------------
# 8. CONFUSION MATRIX
# --------------------------------------------------

def show_confusion_matrices(
    best_models, Xte, yte
):

    print("\nCONFUSION MATRICES - TEST DATA")
    print("-" * 45)

    for name, model in best_models.items():

        probabilities = model.predict_proba(Xte)[:, 1]

        predictions = (
            probabilities >= THRESHOLD
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            yte,
            predictions,
            labels=[0, 1]
        ).ravel()

        print(f"\n{name}")
        print(f"True Negatives  : {tn}")
        print(f"False Positives : {fp}")
        print(f"False Negatives : {fn}")
        print(f"True Positives  : {tp}")


# --------------------------------------------------
# 9. FEATURE IMPORTANCE
# --------------------------------------------------

def save_feature_importance(
    cols, best_models
):

    rf = best_models["Random Forest"]
    lr = best_models["Logistic Regression"]

    importance = pd.DataFrame({

        "feature": cols,

        "rf_importance": rf.feature_importances_,

        "lr_coefficient": lr[-1].coef_[0]

    })

    importance = importance.sort_values(
        "rf_importance",
        ascending=False
    )

    importance.round(4).to_csv(
        RESULTS / "feature_importance.csv",
        index=False
    )

    print("\nTOP 8 FEATURES")
    print("-" * 45)

    print(
        importance.head(8)
        .round(3)
        .to_string(index=False)
    )


# --------------------------------------------------
# 10. SAVE RESULTS AND MODELS
# --------------------------------------------------

def save_outputs(
    rows, chosen, best_models
):

    results = pd.DataFrame(rows).round(3)

    results.to_csv(
        RESULTS / "completion_metrics.csv",
        index=False
    )

    with open(
        RESULTS / "chosen_settings.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            chosen,
            f,
            indent=2
        )

    joblib.dump(
        best_models["Logistic Regression"],
        MODELS / "completion_logreg.joblib"
    )

    joblib.dump(
        best_models["Random Forest"],
        MODELS / "completion_rf.joblib"
    )

    print("\nRESULT FILES SAVED")
    print("-" * 45)

    print("ml/results/completion_metrics.csv")
    print("ml/results/chosen_settings.json")
    print("ml/results/feature_importance.csv")

    print("\nSAVED MODELS")
    print("ml/models/completion_logreg.joblib")
    print("ml/models/completion_rf.joblib")


# --------------------------------------------------
# 11. MAIN EXECUTION
# --------------------------------------------------

def main():

    (
        cols,
        target,
        Xtr,
        ytr,
        Xva,
        yva,
        Xte,
        yte
    ) = load_data()

    print("\nTRAINING MODELS")
    print("=" * 45)

    best_models, chosen = train_models(
        Xtr, ytr, Xva, yva
    )

    rows = []

    # Evaluate the simple rule-based baseline.
    add_rule_baseline(
        rows, Xva, yva, Xte, yte
    )

    # Evaluate selected machine-learning models.
    rows.extend(
        evaluate_models(
            best_models,
            Xva, yva,
            Xte, yte
        )
    )

    results = pd.DataFrame(rows).round(3)

    print("\nCHOSEN SETTINGS")
    print("-" * 45)
    print(json.dumps(chosen, indent=2))

    for split in ("validation", "test"):

        print(f"\n{split.upper()} RESULTS")
        print("-" * 45)

        print(
            results[results["split"] == split]
            .drop(columns="split")
            .to_string(index=False)
        )

    show_confusion_matrices(
        best_models, Xte, yte
    )

    save_feature_importance(
        cols, best_models
    )

    save_outputs(
        rows, chosen, best_models
    )

    print("\nMODULE 2 MODEL TRAINING COMPLETED.")


if __name__ == "__main__":
    main()
