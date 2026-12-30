from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = [
    "TSH_mIU_L",
    "FT3_pg_mL",
    "FT4_ng_dL",
    "TPOAb_IU_mL",
    "Ferritin_ng_mL",
    "VitaminD_ng_mL",
    "Haemoglobin_g_dL",
]
TARGET_COLUMN = "EPDS_Result"
LEAKAGE_COLUMN = "EPDS_Score"


def load_dataset(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    expected = set(FEATURE_COLUMNS + [LEAKAGE_COLUMN, TARGET_COLUMN])
    missing = expected - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    unexpected = set(frame.columns) - expected
    if unexpected:
        raise ValueError(f"Unexpected columns are not permitted: {sorted(unexpected)}")
    return frame


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        [("numeric", numeric_pipeline, FEATURE_COLUMNS)],
        remainder="drop",
    )


def validate_dataset(frame: pd.DataFrame) -> list[str]:
    errors = []
    for column in FEATURE_COLUMNS:
        if not pd.api.types.is_numeric_dtype(frame[column]):
            errors.append(f"{column} must be numeric")
    if frame[TARGET_COLUMN].isna().any():
        errors.append("EPDS_Result contains missing labels")
    unexpected_labels = set(frame[TARGET_COLUMN].dropna()) - {"Low", "Medium", "High"}
    if unexpected_labels:
        errors.append(f"Unexpected EPDS_Result labels: {sorted(unexpected_labels)}")
    return errors


def feature_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[FEATURE_COLUMNS].copy()
