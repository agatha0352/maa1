from __future__ import annotations

from pathlib import Path
import json
import joblib

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from three_phase_data import (
    PHASE1_FEATURES,
    PHASE2_FEATURES,
    PHASE3_FEATURES,
    load_phase_frames,
    validate_phase_frames,
)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "clinical_ppd_app" / "three_phase_models"
RESULTS = OUT / "evaluation"


def preprocessor(features: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                features,
            )
        ]
    )


def models() -> dict:
    return {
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
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            objective="multi:softprob",
            eval_metric="mlogloss",
            num_class=3,
            random_state=42,
            n_jobs=-1,
        ),
    }


def metrics(y_true: np.ndarray, y_pred: np.ndarray, probabilities: np.ndarray) -> dict:
    y_bin = np.eye(probabilities.shape[1])[y_true]
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc_macro": float(
            roc_auc_score(y_bin, probabilities, average="macro", multi_class="ovr")
        ),
        "pr_auc_macro": float(
            average_precision_score(y_bin, probabilities, average="macro")
        ),
    }


def train_phase(
    name: str,
    frame: pd.DataFrame,
    features: list[str],
    target_column: str,
) -> dict:
    encoder = LabelEncoder()
    target = encoder.fit_transform(frame[target_column])
    participant_ids = frame["Participant_ID"].to_numpy()
    unique_ids = np.unique(participant_ids)
    id_train, id_test = train_test_split(
        unique_ids,
        test_size=0.20,
        random_state=42,
    )
    train_mask = np.isin(participant_ids, id_train)
    test_mask = np.isin(participant_ids, id_test)
    train_x = frame.loc[train_mask, features]
    test_x = frame.loc[test_mask, features]
    train_y = target[train_mask]
    test_y = target[test_mask]

    rows = []
    fitted = {}
    matrices = {}
    reports = {}
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for model_name, estimator in models().items():
        pipeline = Pipeline(
            [
                ("preprocessing", preprocessor(features)),
                ("model", estimator),
            ]
        )
        pipeline.fit(train_x, train_y)
        predictions = pipeline.predict(test_x)
        probabilities = pipeline.predict_proba(test_x)
        result = metrics(test_y, predictions, probabilities)
        result["model"] = model_name
        rows.append(result)
        fitted[model_name] = pipeline
        matrices[model_name] = confusion_matrix(
            test_y, predictions, labels=range(len(encoder.classes_))
        ).tolist()
        reports[model_name] = classification_report(
            test_y,
            predictions,
            target_names=encoder.classes_.tolist(),
            output_dict=True,
            zero_division=0,
        )

    comparison = pd.DataFrame(rows)
    selected_name = comparison.sort_values(
        ["f1_macro", "recall_macro"], ascending=False
    ).iloc[0]["model"]
    selected = fitted[selected_name]
    joblib.dump(selected, OUT / f"{name}_model.pkl")
    joblib.dump(
        {
            "features": features,
            "target": target_column,
            "participant_id": "Participant_ID",
            "classes": encoder.classes_.tolist(),
            "test_participant_ids": id_test.tolist(),
            "random_state": 42,
        },
        OUT / f"{name}_metadata.pkl",
    )
    joblib.dump(encoder, OUT / f"{name}_target_encoder.pkl")
    comparison.to_csv(RESULTS / f"{name}_comparison.csv", index=False)
    (RESULTS / f"{name}_confusion_matrices.json").write_text(
        json.dumps(matrices, indent=2),
        encoding="utf-8",
    )
    (RESULTS / f"{name}_classification_reports.json").write_text(
        json.dumps(reports, indent=2),
        encoding="utf-8",
    )
    return {
        "selected_model": selected_name,
        "comparison": comparison,
        "test_ids": id_test,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    frames = load_phase_frames()
    errors = validate_phase_frames(frames)
    if errors:
        raise ValueError("; ".join(errors))

    phase1 = frames["phase1"]
    phase2 = frames["phase2"]
    phase3 = frames["phase3"]

    phase1_target = "Future_EPDS_Result"
    phase2_target = "Future_EPDS_Result"
    phase3_target = "EPDS_Result"

    phase1_result = train_phase(
        "phase1", phase1, PHASE1_FEATURES, phase1_target
    )
    phase2_result = train_phase(
        "phase2", phase2, PHASE2_FEATURES, phase2_target
    )
    phase3_result = train_phase(
        "phase3", phase3, PHASE3_FEATURES, phase3_target
    )

    combined = frames["phase1"].merge(
        frames["phase2"],
        on="Participant_ID",
        suffixes=("_T1", "_T2"),
    )
    combined_features = [
        f"{column}_T1" for column in PHASE1_FEATURES
    ] + [f"{column}_T2" for column in PHASE2_FEATURES]
    combined_target = "Future_EPDS_Result_T1"
    combined_result = train_phase(
        "combined", combined, combined_features, combined_target
    )

    summary = {
        "phase1": phase1_result["selected_model"],
        "phase2": phase2_result["selected_model"],
        "combined": combined_result["selected_model"],
        "phase3": phase3_result["selected_model"],
    }
    (RESULTS / "selected_models.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(summary)


if __name__ == "__main__":
    main()
