from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from preprocessing import load_bangladesh, split_features_targets


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ppd_bangladesh" / "PPD_dataset_v3.csv"
OUT = ROOT / "stage_3_1_results"
MODEL = ROOT / "models" / "ppd_xgboost_candidate.joblib"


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
    pipeline = joblib.load(MODEL)
    preprocessor = pipeline.named_steps["preprocessing"]
    classifier = pipeline.named_steps["model"]
    transformed = preprocessor.transform(test_x)
    feature_names = preprocessor.get_feature_names_out()
    explainer = shap.TreeExplainer(classifier)
    values = explainer(transformed)
    if values.values.ndim == 3:
        mean_abs = np.mean(np.abs(values.values), axis=(0, 2))
    else:
        mean_abs = np.mean(np.abs(values.values), axis=0)
    shap_frame = pd.DataFrame(
        {"feature": feature_names, "mean_abs_shap": mean_abs}
    ).sort_values("mean_abs_shap", ascending=False)
    shap_frame.to_csv(OUT / "xgboost_shap_feature_summary.csv", index=False)

    top = shap_frame.head(15)
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(top["feature"][::-1], top["mean_abs_shap"][::-1])
    ax.set_title("XGBoost SHAP Mean Absolute Contributions")
    ax.set_xlabel("Mean |SHAP|")
    fig.tight_layout()
    fig.savefig(OUT / "xgboost_shap_feature_summary.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
