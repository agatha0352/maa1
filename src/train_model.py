from __future__ import annotations

from pathlib import Path
import json
import joblib

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, recall_score
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from xgboost import XGBClassifier

from preprocessing import build_preprocessor, load_bangladesh, split_features_targets
from evaluation import (
    multilabel_metrics,
    probability_metrics,
    save_confusion_matrix,
)


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ppd_bangladesh" / "PPD_dataset_v3.csv"
OUT = ROOT / "stage_3_results"
MODEL_DIR = ROOT / "models"


def model_catalog() -> dict:
    return {
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=-1,
        ),
        "svc": SVC(
            kernel="rbf",
            C=2.0,
            probability=True,
            class_weight="balanced",
            random_state=42,
        ),
    }


def run_model(
    name: str,
    estimator,
    features: pd.DataFrame,
    target: np.ndarray,
) -> dict:
    pipeline = Pipeline(
        [
            ("preprocessing", build_preprocessor(features)),
            ("model", estimator),
        ]
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_validate(
        pipeline,
        features,
        target,
        cv=cv,
        scoring={
            "accuracy": "accuracy",
            "precision_macro": "precision_macro",
            "recall_macro": "recall_macro",
            "f1_macro": "f1_macro",
        },
        n_jobs=-1,
    )
    return {
        "model": name,
        "cv_accuracy_mean": float(scores["test_accuracy"].mean()),
        "cv_precision_macro_mean": float(scores["test_precision_macro"].mean()),
        "cv_recall_macro_mean": float(scores["test_recall_macro"].mean()),
        "cv_f1_macro_mean": float(scores["test_f1_macro"].mean()),
        "cv_accuracy_std": float(scores["test_accuracy"].std()),
    }


def train_and_evaluate(
    features: pd.DataFrame,
    target: np.ndarray,
    labels: list[str],
) -> tuple[dict, pd.DataFrame, dict]:
    train_x, test_x, train_y, test_y = train_test_split(
        features,
        target,
        test_size=0.20,
        stratify=target,
        random_state=42,
    )
    results = []
    fitted = {}
    test_results = {}
    for name, estimator in model_catalog().items():
        cv = run_model(name, estimator, features, target)
        pipeline = Pipeline(
            [
                ("preprocessing", build_preprocessor(features)),
                ("model", estimator),
            ]
        )
        pipeline.fit(train_x, train_y)
        predictions = pipeline.predict(test_x)
        probabilities = pipeline.predict_proba(test_x)
        metrics = multilabel_metrics(test_y, predictions)
        metrics.update(probability_metrics(test_y, probabilities))
        metrics.update(
            {
                "model": name,
                "false_negative_rate_macro": float(
                    1 - metrics["recall_macro"]
                ),
            }
        )
        results.append(metrics)
        fitted[name] = pipeline
        test_results[name] = (test_y, predictions, probabilities)
    return (
        {"cv": [run_model(name, estimator, features, target) for name, estimator in model_catalog().items()]},
        pd.DataFrame(results),
        {"train_x": train_x, "test_x": test_x, "test_results": test_results, "fitted": fitted},
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    frame = load_bangladesh(DATA)
    features, target_series = split_features_targets(frame)
    encoder = LabelEncoder()
    target = encoder.fit_transform(target_series)

    cv_results, test_results, artifacts = train_and_evaluate(
        features,
        target,
        encoder.classes_.tolist(),
    )

    cv_frame = pd.DataFrame(cv_results["cv"])
    cv_frame.to_csv(OUT / "cross_validation_results.csv", index=False)
    test_results.to_csv(OUT / "test_set_results.csv", index=False)

    selected_name = test_results.sort_values(
        ["recall_macro", "f1_macro"], ascending=False
    ).iloc[0]["model"]
    selected = artifacts["fitted"][selected_name]
    joblib.dump(selected, MODEL_DIR / "ppd_screening_model.joblib")
    joblib.dump(encoder, MODEL_DIR / "target_encoder.joblib")
    joblib.dump(features.columns.tolist(), MODEL_DIR / "feature_columns.joblib")

    test_y, predictions, probabilities = artifacts["test_results"][selected_name]
    save_confusion_matrix(
        test_y,
        predictions,
        list(range(len(encoder.classes_))),
        OUT / "confusion_matrix.png",
    )

    selected_metrics = test_results[
        test_results["model"] == selected_name
    ].iloc[0].to_dict()
    selected_metrics["selected_model"] = selected_name
    selected_metrics["target_classes"] = encoder.classes_.tolist()
    (OUT / "selected_model_metrics.json").write_text(
        json.dumps(selected_metrics, indent=2),
        encoding="utf-8",
    )

    inconsistent = frame[frame["_mapping_inconsistent"]]
    inconsistent_records = inconsistent[
        ["sr", "EPDS Score", "EPDS Result", "_mapping_expected"]
    ].rename(
        columns={
            "sr": "Record_ID",
            "EPDS Score": "Original_EPDS_Score",
            "EPDS Result": "Supplied_EPDS_Result",
            "_mapping_expected": "Expected_EPDS_Result",
        }
    )
    inconsistent_records["Flag"] = "KNOWN_SOURCE_INCONSISTENCY"
    inconsistent_records.to_csv(
        OUT / "known_inconsistent_records.csv", index=False
    )

    sensitivity_frame = frame.loc[~frame["_mapping_inconsistent"]].copy()
    sensitivity_features, sensitivity_target_series = split_features_targets(
        sensitivity_frame
    )
    sensitivity_encoder = LabelEncoder()
    sensitivity_target = sensitivity_encoder.fit_transform(
        sensitivity_target_series
    )
    sensitivity_train_x, sensitivity_test_x, sensitivity_train_y, sensitivity_test_y = (
        train_test_split(
            sensitivity_features,
            sensitivity_target,
            test_size=0.20,
            stratify=sensitivity_target,
            random_state=42,
        )
    )
    sensitivity_model = model_catalog()["random_forest"]
    sensitivity_pipeline = Pipeline(
        [
            ("preprocessing", build_preprocessor(sensitivity_features)),
            ("model", sensitivity_model),
        ]
    )
    sensitivity_pipeline.fit(sensitivity_train_x, sensitivity_train_y)
    sensitivity_predictions = sensitivity_pipeline.predict(sensitivity_test_x)
    sensitivity_probabilities = sensitivity_pipeline.predict_proba(sensitivity_test_x)
    sensitivity_metrics = multilabel_metrics(
        sensitivity_test_y, sensitivity_predictions
    )
    sensitivity_metrics.update(
        probability_metrics(sensitivity_test_y, sensitivity_probabilities)
    )

    sensitivity = pd.DataFrame(
        [
            {
                "Scenario": "All records retained",
                "Rows": len(frame),
                "Inconsistent_records": int(frame["_mapping_inconsistent"].sum()),
                "Selected_model": selected_name,
                "Recall_macro": selected_metrics["recall_macro"],
                "F1_macro": selected_metrics["f1_macro"],
                "ROC_AUC_OVR_macro": selected_metrics["roc_auc_ovr_macro"],
                "PR_AUC_macro": selected_metrics["pr_auc_macro"],
            },
            {
                "Scenario": "Inconsistent records excluded",
                "Rows": int((~frame["_mapping_inconsistent"]).sum()),
                "Inconsistent_records": 0,
                "Selected_model": "random_forest",
                "Recall_macro": sensitivity_metrics["recall_macro"],
                "F1_macro": sensitivity_metrics["f1_macro"],
                "ROC_AUC_OVR_macro": sensitivity_metrics["roc_auc_ovr_macro"],
                "PR_AUC_macro": sensitivity_metrics["pr_auc_macro"],
            },
        ]
    )
    sensitivity.to_csv(OUT / "sensitivity_analysis.csv", index=False)

    report = [
        "# Stage 3: Preprocessing and Model Development",
        "",
        "## Data handling",
        "",
        "- Original Bangladesh CSV was read without modification.",
        "- 16 inconsistent outcome records were retained and flagged.",
        "- No source-author-confirmed correction was applied.",
        "- Participant split occurred before preprocessing using an 80/20 ",
        "stratified train-test split.",
        "- Numerical missing values were median-imputed and scaled.",
        "- Categorical missing values were mode-imputed and one-hot encoded.",
        "",
        "## Leakage exclusions",
        "",
        "- `EPDS Score`, `EPDS Result`, EPDS items and PHQ-9 items/scores/results "
        "were excluded.",
        "- PHQ-2 depression items were excluded as proxy depression outcome "
        "information.",
        "- `sr` was excluded as an identifier.",
        "",
        "## Outcome",
        "",
        "- Target: `EPDS Result`.",
        "- Classes: Low, Medium, High.",
        "- Target is a questionnaire-derived screening category, not a diagnosis.",
        "",
        "## Models",
        "",
        "- Logistic Regression",
        "- Random Forest",
        "- XGBoost",
        "- Support Vector Machine",
        "",
        "Models were compared with five-fold stratified cross-validation and "
        "held-out test metrics.",
        "",
        "## Approved inconsistency handling",
        "",
        "- All 16 records remain unchanged.",
        "- `known_inconsistent_records.csv` preserves the original label and "
        "documents the inconsistency.",
        "- Performance interpretation must consider these source inconsistencies.",
        "",
        "## Sensitivity analysis",
        "",
        "A sensitivity run using Random Forest was completed with the 16 ",
        "inconsistent records excluded. Results are in "
        "`sensitivity_analysis.csv`; the source inconsistencies should remain ",
        "visible when interpreting the main model.",
        "",
        "## Limitation",
        "",
        "The result is research-support screening, not diagnosis.",
    ]
    (OUT / "stage_3_report.md").write_text("\n".join(report), encoding="utf-8")


if __name__ == "__main__":
    main()
