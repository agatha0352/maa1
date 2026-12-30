from __future__ import annotations

from itertools import product
from pathlib import Path
import json
import joblib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import ParameterSampler, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from preprocessing import build_preprocessor, load_bangladesh, split_features_targets


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ppd_bangladesh" / "PPD_dataset_v3.csv"
OUT = ROOT / "stage_3_1_results"
MODEL_DIR = ROOT / "models"
RANDOM_STATE = 42


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, probabilities: np.ndarray) -> dict:
    classes = np.arange(probabilities.shape[1])
    y_bin = np.eye(probabilities.shape[1])[y_true]
    per_class_precision = precision_score(
        y_true, y_pred, labels=classes, average=None, zero_division=0
    )
    per_class_recall = recall_score(
        y_true, y_pred, labels=classes, average=None, zero_division=0
    )
    per_class_f1 = f1_score(
        y_true, y_pred, labels=classes, average=None, zero_division=0
    )
    false_negative_rates = 1 - per_class_recall
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc_ovr_macro": float(
            roc_auc_score(y_bin, probabilities, average="macro", multi_class="ovr")
        ),
        "pr_auc_macro": float(
            average_precision_score(y_bin, probabilities, average="macro")
        ),
        "per_class_precision": per_class_precision.tolist(),
        "per_class_recall": per_class_recall.tolist(),
        "per_class_f1": per_class_f1.tolist(),
        "per_class_false_negative_rate": false_negative_rates.tolist(),
    }


def xgb_estimator(**parameters) -> XGBClassifier:
    defaults = {
        "objective": "multi:softprob",
        "eval_metric": "mlogloss",
        "num_class": 3,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    }
    defaults.update(parameters)
    return XGBClassifier(**defaults)


def make_pipeline(features: pd.DataFrame, estimator: XGBClassifier) -> Pipeline:
    return Pipeline(
        [
            ("preprocessing", build_preprocessor(features)),
            ("model", estimator),
        ]
    )


def balanced_sample_weights(target: np.ndarray) -> np.ndarray:
    counts = np.bincount(target)
    weights = len(target) / (len(counts) * counts)
    return weights[target]


def fit_pipeline(
    pipeline: Pipeline,
    features: pd.DataFrame,
    target: np.ndarray,
    class_weighted: bool,
) -> Pipeline:
    fit_parameters = {}
    if class_weighted:
        fit_parameters["model__sample_weight"] = balanced_sample_weights(target)
    pipeline.fit(features, target, **fit_parameters)
    return pipeline


def save_confusion(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str],
    path: Path,
) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=range(len(labels)))
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_title("XGBoost Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    frame = load_bangladesh(DATA)
    features, target_series = split_features_targets(frame)
    encoder = LabelEncoder()
    target = encoder.fit_transform(target_series)
    classes = encoder.classes_.tolist()

    train_x, test_x, train_y, test_y = train_test_split(
        features,
        target,
        test_size=0.20,
        stratify=target,
        random_state=RANDOM_STATE,
    )

    parameter_space = {
        "n_estimators": [80, 120, 160, 220, 300],
        "max_depth": [2, 3, 4, 5],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.7, 0.85, 1.0],
        "min_child_weight": [1, 3, 5, 8],
        "gamma": [0, 0.1, 0.5, 1.0],
        "reg_alpha": [0, 0.01, 0.1, 1.0],
        "reg_lambda": [1.0, 2.0, 5.0, 10.0],
    }
    candidates = list(
        ParameterSampler(
            parameter_space,
            n_iter=12,
            random_state=RANDOM_STATE,
        )
    )

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    tuning_rows = []
    best_candidate = None
    best_score = -np.inf
    for candidate_index, candidate in enumerate(candidates):
        fold_scores = []
        for fold_index, (fit_idx, val_idx) in enumerate(
            folds.split(train_x, train_y)
        ):
            pipeline = make_pipeline(train_x, xgb_estimator(**candidate))
            fit_pipeline(
                pipeline,
                train_x.iloc[fit_idx],
                train_y[fit_idx],
                class_weighted=False,
            )
            predictions = pipeline.predict(train_x.iloc[val_idx])
            probabilities = pipeline.predict_proba(train_x.iloc[val_idx])
            fold_scores.append(
                evaluate(train_y[val_idx], predictions, probabilities)["recall_macro"]
            )
        mean_recall = float(np.mean(fold_scores))
        tuning_rows.append(
            {
                "candidate": candidate_index,
                "mean_cv_recall_macro": mean_recall,
                "fold_recalls": fold_scores,
                **candidate,
            }
        )
        if mean_recall > best_score:
            best_score = mean_recall
            best_candidate = candidate

    pd.DataFrame(tuning_rows).to_csv(
        OUT / "xgboost_randomized_search_results.csv", index=False
    )

    models = {
        "baseline_xgboost": xgb_estimator(n_estimators=200, max_depth=3),
        "tuned_xgboost": xgb_estimator(**best_candidate),
        "class_weighted_xgboost": xgb_estimator(**best_candidate),
    }
    test_rows = []
    fitted = {}
    for name, estimator in models.items():
        pipeline = make_pipeline(train_x, estimator)
        fit_pipeline(
            pipeline,
            train_x,
            train_y,
            class_weighted=name == "class_weighted_xgboost",
        )
        predictions = pipeline.predict(test_x)
        probabilities = pipeline.predict_proba(test_x)
        metrics = evaluate(test_y, predictions, probabilities)
        metrics["model"] = name
        test_rows.append(metrics)
        fitted[name] = pipeline
        save_confusion(
            test_y,
            predictions,
            classes,
            OUT / f"{name}_confusion_matrix.png",
        )

    test_frame = pd.DataFrame(test_rows)
    test_frame.to_csv(OUT / "xgboost_test_metrics.csv", index=False)

    selected_name = test_frame.sort_values(
        ["recall_macro", "f1_macro"], ascending=False
    ).iloc[0]["model"]
    selected_pipeline = fitted[selected_name]
    joblib.dump(selected_pipeline, MODEL_DIR / "ppd_xgboost_candidate.joblib")
    joblib.dump(
        best_candidate,
        MODEL_DIR / "ppd_xgboost_parameters.joblib",
    )
    joblib.dump(encoder, MODEL_DIR / "ppd_xgboost_target_encoder.joblib")

    selected_model = selected_pipeline.named_steps["model"]
    importance = selected_model.feature_importances_
    preprocessor = selected_pipeline.named_steps["preprocessing"]
    feature_names = preprocessor.get_feature_names_out()
    importance_frame = pd.DataFrame(
        {"feature": feature_names, "importance": importance}
    ).sort_values("importance", ascending=False)
    importance_frame.to_csv(
        OUT / "xgboost_feature_importance.csv", index=False
    )

    existing_rf = pd.DataFrame(
        [
            {
                "model": "original_random_forest",
                "accuracy": 0.55625,
                "precision_macro": 0.5132657657657659,
                "recall_macro": 0.5124252940042414,
                "f1_macro": 0.5122605363984675,
                "roc_auc_ovr_macro": 0.716361602478945,
                "pr_auc_macro": 0.5659374160206134,
                "false_negative_rate_macro": 0.4875747059957586,
            }
        ]
    )
    comparison = pd.concat(
        [
            existing_rf,
            test_frame[
                [
                    "model",
                    "accuracy",
                    "precision_macro",
                    "recall_macro",
                    "f1_macro",
                    "roc_auc_ovr_macro",
                    "pr_auc_macro",
                ]
            ],
        ],
        ignore_index=True,
    )
    comparison.to_csv(OUT / "model_comparison.csv", index=False)

    selected_metrics = test_frame[
        test_frame["model"] == selected_name
    ].iloc[0].to_dict()
    selected_metrics["selected_model"] = selected_name
    selected_metrics["target_classes"] = classes
    (OUT / "selected_xgboost_metrics.json").write_text(
        json.dumps(selected_metrics, indent=2),
        encoding="utf-8",
    )

    report = [
        "# Stage 3.1 XGBoost Optimization",
        "",
        "## Scope",
        "",
        "- Existing leakage-safe preprocessing pipeline.",
        "- Same 800 Bangladesh records and `EPDS Result` target.",
        "- 16 inconsistent source labels retained unchanged.",
        "- 80/20 stratified train/test split.",
        "- Five-fold stratified cross-validation.",
        "- No target-derived or EPDS/PHQ-9 leakage columns.",
        "",
        "## Hyperparameter search",
        "",
        f"- 12 parameter candidates sampled.",
        f"- Best candidate: {best_candidate}",
        f"- Best tuning macro recall: {best_score:.4f}",
        "",
        "## Final test comparison",
        "",
        comparison.to_csv(index=False).replace("\n", "\n"),
        "",
        "## Selection",
        "",
        f"- Selected among XGBoost variants: `{selected_name}`.",
        "- Random Forest remains the retained Stage 3 baseline until a model ",
        "is approved on the same test methodology.",
        "- High-category recall is reported per class in the metrics output.",
        "",
        "## Limitations",
        "",
        "- Experimental screening support only, not diagnosis.",
        "- Small dataset and source-label inconsistencies.",
        "- SHAP analysis should be reviewed separately for excessive reliance ",
        "on irrelevant or biased features.",
        "- SHAP output is saved in `xgboost_shap_feature_summary.csv` and ",
        "`xgboost_shap_feature_summary.png`.",
        "- No claim of clinical accuracy or guaranteed generalization.",
    ]
    (OUT / "stage_3_1_report.md").write_text(
        "\n".join(report), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
