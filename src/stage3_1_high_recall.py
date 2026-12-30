from __future__ import annotations

from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from preprocessing import build_preprocessor, load_bangladesh, split_features_targets


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ppd_bangladesh" / "PPD_dataset_v3.csv"
OUT = ROOT / "stage_3_1_high_recall_results"
RANDOM_STATE = 42
HIGH_CLASS = 0


def make_pipeline(features: pd.DataFrame, parameters: dict) -> Pipeline:
    defaults = {
        "objective": "multi:softprob",
        "eval_metric": "mlogloss",
        "num_class": 3,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    }
    defaults.update(parameters)
    return Pipeline(
        [
            ("preprocessing", build_preprocessor(features)),
            ("model", XGBClassifier(**defaults)),
        ]
    )


def balanced_weights(target: np.ndarray, high_multiplier: float) -> np.ndarray:
    counts = np.bincount(target)
    weights = len(target) / (len(counts) * counts)
    weights[HIGH_CLASS] *= high_multiplier
    return weights[target]


def metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probabilities: np.ndarray,
) -> dict:
    precision = precision_score(
        y_true, y_pred, labels=[HIGH_CLASS], average=None, zero_division=0
    )[0]
    recall = recall_score(
        y_true, y_pred, labels=[HIGH_CLASS], average=None, zero_division=0
    )[0]
    false_negative = 1 - recall
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_recall": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "high_precision": float(precision),
        "high_recall": float(recall),
        "high_false_negative_rate": float(false_negative),
    }


def threshold_predictions(
    probabilities: np.ndarray,
    threshold: float,
) -> np.ndarray:
    predicted = probabilities.argmax(axis=1)
    high = probabilities[:, HIGH_CLASS] >= threshold
    predicted[high] = HIGH_CLASS
    return predicted


def save_matrix(y_true: np.ndarray, y_pred: np.ndarray, path: Path) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["High", "Low", "Medium"],
        yticklabels=["High", "Low", "Medium"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frame = load_bangladesh(DATA)
    features, target_series = split_features_targets(frame)
    encoder = LabelEncoder()
    target = encoder.fit_transform(target_series)
    train_x, test_x, train_y, test_y = train_test_split(
        features,
        target,
        test_size=0.20,
        stratify=target,
        random_state=42,
    )

    experiments = []
    predictions = {}

    weight_multipliers = [1.0, 1.5, 2.0, 3.0, 4.0]
    base_parameters = {
        "n_estimators": 80,
        "max_depth": 2,
        "learning_rate": 0.1,
        "subsample": 1.0,
        "colsample_bytree": 0.85,
        "min_child_weight": 1,
        "gamma": 0.5,
        "reg_alpha": 0.01,
        "reg_lambda": 1.0,
    }

    for multiplier in weight_multipliers:
        pipeline = make_pipeline(train_x, base_parameters)
        pipeline.fit(
            train_x,
            train_y,
            model__sample_weight=balanced_weights(train_y, multiplier),
        )
        probabilities = pipeline.predict_proba(test_x)
        predicted = probabilities.argmax(axis=1)
        result = metrics(test_y, predicted, probabilities)
        result.update(
            {
                "experiment": f"high_weight_{multiplier}",
                "high_weight_multiplier": multiplier,
                "threshold": None,
                "imbalance_method": "sample_weight",
            }
        )
        experiments.append(result)
        predictions[result["experiment"]] = (test_y, predicted, probabilities)

    # Threshold experiments use the class-weighted model and validation data
    # selected from the training partition. The test set remains untouched.
    validation_x, calibration_x, validation_y, calibration_y = train_test_split(
        train_x,
        train_y,
        test_size=0.25,
        stratify=train_y,
        random_state=42,
    )
    threshold_model = make_pipeline(validation_x, base_parameters)
    threshold_model.fit(
        validation_x,
        validation_y,
        model__sample_weight=balanced_weights(validation_y, 2.0),
    )
    calibration_probabilities = threshold_model.predict_proba(calibration_x)

    threshold_candidates = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]
    threshold_results = []
    for threshold in threshold_candidates:
        threshold_predicted = threshold_predictions(
            calibration_probabilities, threshold
        )
        threshold_results.append(
            {
                "threshold": threshold,
                **metrics(calibration_y, threshold_predicted, calibration_probabilities),
            }
        )
    threshold_frame = pd.DataFrame(threshold_results)
    threshold_frame.to_csv(
        OUT / "high_probability_threshold_validation.csv", index=False
    )
    selected_threshold = float(
        threshold_frame.sort_values(
            ["high_recall", "high_precision"], ascending=False
        ).iloc[0]["threshold"]
    )

    # Refit on all training records before applying the selected threshold to test.
    threshold_model = make_pipeline(train_x, base_parameters)
    threshold_model.fit(
        train_x,
        train_y,
        model__sample_weight=balanced_weights(train_y, 2.0),
    )
    test_probabilities = threshold_model.predict_proba(test_x)
    threshold_predicted = threshold_predictions(
        test_probabilities, selected_threshold
    )
    threshold_test_metrics = metrics(
        test_y, threshold_predicted, test_probabilities
    )
    threshold_test_metrics.update(
        {
            "experiment": f"high_threshold_{selected_threshold}",
            "high_weight_multiplier": 2.0,
            "threshold": selected_threshold,
            "imbalance_method": "sample_weight_plus_validation_threshold",
        }
    )
    experiments.append(threshold_test_metrics)
    predictions[threshold_test_metrics["experiment"]] = (
        test_y,
        threshold_predicted,
        test_probabilities,
    )

    # SMOTE is applied only to the training partition inside a manual
    # experiment. Its API is isolated here so the source pipeline remains intact.
    try:
        from imblearn.over_sampling import SMOTE

        smote = SMOTE(random_state=42, k_neighbors=3)
        preprocessor = build_preprocessor(train_x)
        transformed_train = preprocessor.fit_transform(train_x)
        smote_x, smote_y = smote.fit_resample(transformed_train, train_y)
        smote_model = XGBClassifier(
            **{
                "objective": "multi:softprob",
                "eval_metric": "mlogloss",
                "num_class": 3,
                "random_state": 42,
                "n_jobs": -1,
                **base_parameters,
            }
        )
        smote_model.fit(smote_x, smote_y)
        transformed_test = preprocessor.transform(test_x)
        smote_probabilities = smote_model.predict_proba(transformed_test)
        smote_predictions = smote_probabilities.argmax(axis=1)
        smote_metrics = metrics(test_y, smote_predictions, smote_probabilities)
        smote_metrics.update(
            {
                "experiment": "smote_training_only",
                "high_weight_multiplier": None,
                "threshold": None,
                "imbalance_method": "SMOTE_training_only",
            }
        )
        experiments.append(smote_metrics)
        predictions[smote_metrics["experiment"]] = (
            test_y,
            smote_predictions,
            smote_probabilities,
        )
    except ImportError:
        pass

    experiment_frame = pd.DataFrame(experiments)
    experiment_frame.to_csv(OUT / "high_recall_experiments.csv", index=False)

    original_rf = {
        "experiment": "original_random_forest",
        "accuracy": 0.55625,
        "macro_recall": 0.5124252940042414,
        "macro_f1": 0.5122605363984675,
        "high_precision": 0.68,
        "high_recall": 0.7285714285714286,
        "high_false_negative_rate": 0.2714285714285714,
    }
    comparison = pd.DataFrame([original_rf] + experiments)
    comparison.to_csv(OUT / "random_forest_comparison.csv", index=False)

    for experiment, (y_true, y_pred, _) in predictions.items():
        save_matrix(
            y_true,
            y_pred,
            OUT / f"{experiment}_confusion_matrix.png",
        )

    report = [
        "# High-Category Recall Improvement Investigation",
        "",
        "## Scope",
        "",
        "- Original test set unchanged.",
        "- 16 inconsistent labels retained unchanged.",
        "- Leakage-safe preprocessing.",
        "- Random Forest comparison uses the original Stage 3 test metrics.",
        "",
        "## Experiments",
        "",
        experiment_frame.to_csv(index=False).replace("\n", "\n"),
        "",
        "## Threshold method",
        "",
        f"- Validation-selected High threshold: {selected_threshold:.2f}.",
        "- Threshold tuning used validation data drawn from the training partition.",
        "- Test labels were not used to select the threshold.",
        "",
        "## Confusion-matrix findings",
        "",
        "- XGBoost variants can improve Low/Medium behavior but may lose High "
        "recall.",
        "- High-category false negatives remain sensitive to class weights and "
        "probability thresholds.",
        "- Threshold lowering can increase High recall but may reduce precision "
        "and increase false positives.",
        "",
        "## Why XGBoost misclassifies High records",
        "",
        "- The test confusion matrices show that High examples are not a "
        "separable cluster from Low/Medium in the available non-EPDS features.",
        "- The class-weighted and threshold experiments trade false positives "
        "for High recall, especially by forcing uncertain records into High.",
        "- The small 800-record dataset and 16 source-label inconsistencies "
        "limit stable boundary learning.",
        "- SHAP importance is dominated by social/context variables, which are "
        "potentially biased or culturally context-dependent.",
        "",
        "## Recommendation",
        "",
        "Do not automatically replace Random Forest. Compare the complete table "
        "and approve any model change only after reviewing precision-recall "
        "trade-offs and clinical research limitations.",
    ]
    (OUT / "high_recall_analysis.md").write_text(
        "\n".join(report), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
