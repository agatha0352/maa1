from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "ppd_screening_model.joblib"
ENCODER_PATH = MODEL_DIR / "target_encoder.joblib"
FEATURES_PATH = MODEL_DIR / "feature_columns.joblib"
NUMERIC_FEATURES = {"Age", "Number of the latest pregnancy"}


class PredictionUnavailableError(RuntimeError):
    pass


def load_prediction_artifacts() -> tuple[Any, Any, list[str]]:
    for path in (MODEL_PATH, ENCODER_PATH, FEATURES_PATH):
        if not path.exists():
            raise PredictionUnavailableError(
                f"Required model artifact is missing: {path}"
            )
    model = joblib.load(MODEL_PATH)
    encoder = joblib.load(ENCODER_PATH)
    features = joblib.load(FEATURES_PATH)
    return model, encoder, features


def predict_screening_risk(
    patient: dict[str, Any],
) -> tuple[str, dict[str, float], list[str]]:
    model, encoder, feature_columns = load_prediction_artifacts()
    missing_features = [c for c in feature_columns if c not in patient]
    if missing_features:
        raise PredictionUnavailableError(
            "The model requires these feature fields: "
            + ", ".join(missing_features)
        )

    normalized = {}
    for column in feature_columns:
        value = patient[column]
        if column in NUMERIC_FEATURES:
            try:
                normalized[column] = float(value)
            except (TypeError, ValueError):
                normalized[column] = np.nan
        else:
            normalized[column] = None if value in ("", None) else value
    frame = pd.DataFrame([normalized])
    probabilities = model.predict_proba(frame)[0]
    classes = encoder.inverse_transform(np.arange(len(probabilities)))
    predicted_index = int(np.argmax(probabilities))
    predicted_class = str(classes[predicted_index])
    probability_map = {
        str(label): float(probability)
        for label, probability in zip(classes, probabilities)
    }
    return predicted_class, probability_map, feature_columns


def predict_batch(frame: pd.DataFrame) -> pd.DataFrame:
    model, encoder, feature_columns = load_prediction_artifacts()
    missing = [column for column in feature_columns if column not in frame.columns]
    if missing:
        raise PredictionUnavailableError(
            "Missing required columns: " + ", ".join(missing)
        )
    normalized = frame[feature_columns].copy()
    for column in NUMERIC_FEATURES:
        normalized[column] = pd.to_numeric(normalized[column], errors="coerce")
    for column in normalized.columns:
        if column not in NUMERIC_FEATURES:
            normalized[column] = normalized[column].where(
                normalized[column].notna(), None
            )
    probabilities = model.predict_proba(normalized)
    labels = encoder.inverse_transform(range(probabilities.shape[1]))
    predicted_indices = probabilities.argmax(axis=1)
    result = frame.copy()
    result["Predicted_Category"] = [
        str(labels[index]) for index in predicted_indices
    ]
    for index, label in enumerate(labels):
        result[f"Probability_{label}"] = probabilities[:, index]
    return result
