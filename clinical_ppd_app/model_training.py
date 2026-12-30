from __future__ import annotations

from pathlib import Path
import json
import joblib

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

from preprocessing import (
    TARGET_COLUMN,
    build_preprocessor,
    feature_matrix,
    load_dataset,
    validate_dataset,
)


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "clinical_ppd_app" / "synthetic_ppd_clinical_dataset_1000.csv"
MODELS = ROOT / "clinical_ppd_app" / "models"
RESULTS = ROOT / "clinical_ppd_app" / "model_results"


def model_catalog() -> dict:
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "SVM": SVC(
            kernel="rbf",
            probability=True,
            class_weight="balanced",
            random_state=42,
        ),
    }
    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            objective="multi:softprob",
            eval_metric="mlogloss",
            num_class=3,
            random_state=42,
            n_jobs=-1,
        )
    except ImportError:
        pass
    return models


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, probabilities: np.ndarray) -> dict:
    y_bin = np.eye(probabilities.shape[1])[y_true]
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision Macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "Recall Macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "F1 Macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "ROC-AUC Macro": float(
            roc_auc_score(y_bin, probabilities, average="macro", multi_class="ovr")
        ),
        "PR-AUC Macro": float(
            average_precision_score(y_bin, probabilities, average="macro")
        ),
    }


def train_and_evaluate() -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    frame = load_dataset(DATASET)
    errors = validate_dataset(frame)
    if errors:
        raise ValueError("; ".join(errors))
    features = feature_matrix(frame)
    encoder = LabelEncoder()
    target = encoder.fit_transform(frame[TARGET_COLUMN])

    train_x, test_x, train_y, test_y = train_test_split(
        features,
        target,
        test_size=0.20,
        stratify=target,
        random_state=42,
    )
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    comparison = []
    fitted = {}
    test_results = {}

    for name, estimator in model_catalog().items():
        pipeline = Pipeline(
            [
                ("preprocessing", build_preprocessor()),
                ("model", estimator),
            ]
        )
        cv_scores = cross_val_score(
            pipeline,
            train_x,
            train_y,
            cv=folds,
            scoring="f1_macro",
            n_jobs=-1,
        )
        pipeline.fit(train_x, train_y)
        predictions = pipeline.predict(test_x)
        probabilities = pipeline.predict_proba(test_x)
        metrics = evaluate(test_y, predictions, probabilities)
        metrics["Model"] = name
        metrics["CV F1 Macro"] = float(cv_scores.mean())
        comparison.append(metrics)
        fitted[name] = pipeline
        test_results[name] = {
            "y_true": test_y,
            "y_pred": predictions,
            "probabilities": probabilities,
            "confusion_matrix": confusion_matrix(
                test_y, predictions, labels=range(len(encoder.classes_))
            ).tolist(),
        }

    comparison_frame = pd.DataFrame(comparison)
    return comparison_frame, fitted, pd.DataFrame(test_results)


def save_training_outputs() -> dict:
    MODELS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    frame = load_dataset(DATASET)
    features = feature_matrix(frame)
    encoder = LabelEncoder()
    target = encoder.fit_transform(frame[TARGET_COLUMN])
    train_x, test_x, train_y, test_y = train_test_split(
        features,
        target,
        test_size=0.20,
        stratify=target,
        random_state=42,
    )

    comparison = []
    matrices = {}
    fitted_models = {}
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for name, estimator in model_catalog().items():
        pipeline = Pipeline(
            [
                ("preprocessing", build_preprocessor()),
                ("model", estimator),
            ]
        )
        cv_scores = cross_val_score(
            pipeline,
            train_x,
            train_y,
            cv=folds,
            scoring="f1_macro",
            n_jobs=-1,
        )
        pipeline.fit(train_x, train_y)
        predictions = pipeline.predict(test_x)
        probabilities = pipeline.predict_proba(test_x)
        metrics = evaluate(test_y, predictions, probabilities)
        metrics["Model"] = name
        metrics["CV F1 Macro"] = float(cv_scores.mean())
        comparison.append(metrics)
        matrices[name] = confusion_matrix(
            test_y, predictions, labels=range(len(encoder.classes_))
        ).tolist()
        fitted_models[name] = pipeline

    comparison_frame = pd.DataFrame(comparison)
    comparison_frame.to_csv(RESULTS / "model_comparison.csv", index=False)
    (RESULTS / "confusion_matrices.json").write_text(
        json.dumps(matrices, indent=2), encoding="utf-8"
    )
    selected_name = comparison_frame.sort_values(
        ["F1 Macro", "Recall Macro"], ascending=False
    ).iloc[0]["Model"]
    selected = fitted_models[selected_name]
    joblib.dump(selected, MODELS / "clinical_ppd_model.joblib")
    joblib.dump(encoder, MODELS / "target_encoder.joblib")
    joblib.dump(features.columns.tolist(), MODELS / "feature_columns.joblib")
    joblib.dump(
        {
            "selected_model": selected_name,
            "target": TARGET_COLUMN,
            "excluded_leakage": ["EPDS_Score"],
            "classes": encoder.classes_.tolist(),
            "random_state": 42,
            "test_size": 0.20,
        },
        MODELS / "model_metadata.joblib",
    )
    return {
        "comparison": comparison_frame,
        "selected_model": selected_name,
        "matrices": matrices,
        "classes": encoder.classes_.tolist(),
    }


if __name__ == "__main__":
    output = save_training_outputs()
    print(output["comparison"].to_string(index=False))
    print("Selected:", output["selected_model"])
