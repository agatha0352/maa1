from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap


def explain_prediction(
    model: Any,
    patient_frame: pd.DataFrame,
    feature_columns: list[str],
    top_n: int = 10,
) -> list[tuple[str, float]]:
    try:
        preprocessor = model.named_steps["preprocessing"]
        classifier = model.named_steps["model"]
        transformed = preprocessor.transform(patient_frame)
        feature_names = preprocessor.get_feature_names_out()
        explainer = shap.TreeExplainer(classifier)
        values = explainer(transformed)
        if isinstance(values.values, np.ndarray) and values.values.ndim == 3:
            class_index = int(np.argmax(model.predict_proba(patient_frame)[0]))
            contributions = np.abs(values.values[0, :, class_index])
        else:
            contributions = np.abs(values.values[0])
        ranked = sorted(
            zip(feature_names, contributions),
            key=lambda item: item[1],
            reverse=True,
        )[:top_n]
        return [
            (str(name), float(value))
            for name, value in ranked
            if np.isfinite(value)
        ]
    except Exception:
        return []
