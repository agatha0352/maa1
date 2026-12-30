from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET = "EPDS Result"
IDENTIFIER = "sr"

LEAKAGE_COLUMNS = {
    "EPDS Score",
    "EPDS Result",
    "PHQ9 Score",
    "PHQ9 Result",
    "Little interest or pleasure in doing things",
    "Feeling down, depressed, or hopeless",
    "Trouble falling or staying asleep, or sleeping too much",
    "Feeling tired or having little energy",
    "Poor appetite or overeating",
    "Feeling bad about yourself or that you are a failure or have let yourself or your family down",
    "rouble concentrating on things",
    "Moving or speaking or restlessness",
    "Thoughts that you would be better off dead, or of hurting yourself",
    "You have been able to laugh and see the funny side of things",
    "You have looked forward with enjoyment to things",
    "You have blamed myself unnecessarily when things went wrong",
    "You have been anxious or worried for no good reason",
    "You have felt scared or panicky for no good reason",
    "Things have been getting to you",
    "You have been so unhappy that you have had difficulty sleeping",
    "You have felt sad or miserable",
    "You have been so unhappy that you have been crying",
    "The thought of harming yourself has occurred ",
}

PROXY_LEAKAGE_COLUMNS = {
    "Depression before pregnancy (PHQ2)",
    "Depression during pregnancy (PHQ2)",
}

EXCLUDED_COLUMNS = LEAKAGE_COLUMNS | PROXY_LEAKAGE_COLUMNS | {IDENTIFIER}


def load_bangladesh(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {TARGET, "EPDS Score", "PHQ9 Score"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    frame["_mapping_expected"] = frame["EPDS Score"].map(
        lambda score: "Low"
        if score <= 8
        else "Medium"
        if score <= 12
        else "High"
    )
    frame["_mapping_inconsistent"] = frame[TARGET] != frame["_mapping_expected"]
    frame["_source_record_id"] = frame[IDENTIFIER]
    return frame


def split_features_targets(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    feature_columns = [c for c in frame.columns if c not in EXCLUDED_COLUMNS]
    feature_columns = [
        c
        for c in feature_columns
        if not c.startswith("_")
    ]
    return frame[feature_columns], frame[TARGET]


def build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    numeric = features.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in features.columns if c not in numeric]
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric),
            ("categorical", categorical_pipeline, categorical),
        ]
    )
