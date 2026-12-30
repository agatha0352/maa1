from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from src.prediction import predict_batch, predict_screening_risk


ROOT = Path(__file__).resolve().parents[1]


def test_saved_model_prediction_matches_batch() -> None:
    features = joblib.load(ROOT / "models" / "feature_columns.joblib")
    row = {column: None for column in features}
    row["Age"] = 30
    row["Number of the latest pregnancy"] = 1
    individual = predict_screening_risk(row)
    batch = predict_batch(pd.DataFrame([row]))
    assert individual[0] == batch.iloc[0]["Predicted_Category"]
    for label in ("Low", "Medium", "High"):
        assert abs(
            individual[1][label] - batch.iloc[0][f"Probability_{label}"]
        ) < 1e-12


def test_sample_csv_columns_match_model() -> None:
    features = joblib.load(ROOT / "models" / "feature_columns.joblib")
    sample = pd.read_csv(ROOT / "sample_csv_input.csv")
    missing = [column for column in features if column not in sample.columns]
    assert missing == []
