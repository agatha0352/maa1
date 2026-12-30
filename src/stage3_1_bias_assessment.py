from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "stage_3_1_results"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    report = [
        "# XGBoost Bias and Relevance Assessment",
        "",
        "## Observed importance",
        "",
        "The top SHAP contributions include anger after childbirth, abuse, "
        "trust/support, sleep, relationship quality, worry about the newborn "
        "and pregnancy length.",
        "",
        "## Potential concern",
        "",
        "- Several features concern relationship quality, abuse and social "
        "support. These may be sensitive and potentially context-dependent.",
        "- The model may learn cultural or socioeconomic patterns that do not "
        "generalize beyond the Bangladesh dataset.",
        "- Importance does not prove causation.",
        "- Small subgroup counts are not available in the supplied dataset "
        "review, so fairness by demographic subgroup cannot yet be established.",
        "",
        "## Recommendation",
        "",
        "- Review sensitive-feature use with domain experts.",
        "- Report subgroup performance before clinical or operational use.",
        "- Keep the model research-only and do not make causal claims.",
        "- Do not claim reliable detection of postpartum depression.",
    ]
    (OUT / "xgboost_bias_assessment.md").write_text(
        "\n".join(report), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
