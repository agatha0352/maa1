from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "stage_3_1_results"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    document = [
        "# Selected Baseline Model Decision",
        "",
        "## Decision",
        "",
        "Random Forest remains the selected baseline model for the next research",
        "development steps.",
        "",
        "## Why Random Forest remains selected",
        "",
        "- It has the same leakage-safe preprocessing and test methodology as the",
        "  XGBoost experiments.",
        "- Its balanced test performance is interpretable and reproducible.",
        "- XGBoost weight 1.0 improved several metrics, but not sufficiently to",
        "  justify replacing Random Forest given the remaining screening risk.",
        "- High-category recall remains sensitive to XGBoost class weighting.",
        "- The final model choice must prioritize balanced recall, false-negative",
        "  risk and stability, not algorithm sophistication.",
        "",
        "## Random Forest baseline",
        "",
        "- Test accuracy: 55.63%",
        "- Macro recall: 51.24%",
        "- Macro F1: 51.23%",
        "- Macro ROC-AUC: 71.64%",
        "- Macro PR-AUC: 56.59%",
        "- High-category recall: 72.86%",
        "- High-category false-negative rate: 27.14%",
        "",
        "## XGBoost observations",
        "",
        "The XGBoost weight 1.0 experiment produced:",
        "",
        "- Test accuracy: 57.50%",
        "- Macro recall: 53.00%",
        "- Macro F1: 52.94%",
        "- High-category precision: 70.27%",
        "- High-category recall: 74.29%",
        "- High-category false-negative rate: 25.71%",
        "",
        "This is a modest improvement over Random Forest, but it does not remove",
        "substantial misclassification risk.",
        "",
        "## XGBoost limitations",
        "",
        "- High-category false-negative rate remains 25.71% with weight 1.0.",
        "- Higher weights increase High recall but reduce precision and balanced",
        "  macro performance.",
        "- A 0.15 validation-selected threshold produced 97.14% High recall but",
        "  only 47.89% High precision and 34.72% macro F1.",
        "- SMOTE training-only did not provide a convincing overall improvement.",
        "- The 800-record dataset is small and contains 16 known source-label",
        "  inconsistencies.",
        "",
        "## Weight sensitivity",
        "",
        "| Weight | Accuracy | Macro Recall | Macro F1 | High Precision |",
        "| High Recall | High FN Rate |",
        "|---:|---:|---:|---:|---:|---:|---:|",
        "| 1.0 | 57.50% | 53.00% | 52.94% | 70.27% | 74.29% | 25.71% |",
        "| 1.5 | 56.88% | 50.99% | 50.40% | 59.57% | 80.00% | 20.00% |",
        "| 2.0 | 58.75% | 51.22% | 49.23% | 58.49% | 88.57% | 11.43% |",
        "| 3.0 | 55.00% | 46.73% | 43.55% | 53.39% | 90.00% | 10.00% |",
        "| 4.0 | 53.13% | 44.01% | 38.93% | 52.00% | 92.86% | 7.14% |",
        "",
        "## Preserved artifacts",
        "",
        "- Random Forest model: `models/ppd_screening_model.joblib`",
        "- XGBoost candidate: `models/ppd_xgboost_candidate.joblib`",
        "- XGBoost parameters: `models/ppd_xgboost_parameters.joblib`",
        "- Stage 3 and Stage 3.1 reports/results remain in the project.",
        "",
        "## Clinical status",
        "",
        "Both models are experimental research screening-support models. Neither",
        "diagnoses postpartum depression and neither has demonstrated reliable",
        "clinical detection performance.",
    ]
    (OUT / "selected_model_decision.md").write_text(
        "\n".join(document), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
