from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "stage_4_dataset_comparison"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    bangladesh = pd.read_csv(
        ROOT / "data" / "ppd_bangladesh" / "PPD_dataset_v3.csv"
    )
    features = joblib.load(ROOT / "models" / "feature_columns.joblib")
    clinical_terms = [
        "TSH",
        "TPOAb",
        "ferritin",
        "vitamin D",
        "fetal",
        "weight",
        "hemoglobin",
        "thyroid",
        "cortisol",
        "estradiol",
        "progesterone",
        "prolactin",
    ]
    clinical_hits = {
        term: [c for c in bangladesh.columns if term.lower() in c.lower()]
        for term in clinical_terms
    }

    comparison = pd.DataFrame(
        [
            {
                "Dataset": "Bangladesh PPD",
                "Rows": len(bangladesh),
                "Columns": len(bangladesh.columns),
                "Target": "EPDS Result",
                "Target_Type": "Questionnaire-derived three-class screening category",
                "Clinical_Lab_Features": "None of TSH, TPOAb, ferritin, vitamin D, thyroid, cortisol or hemoglobin",
                "Obstetric_Features": "Age, pregnancy length, pregnancy number, mode of delivery",
                "Psychosocial_Features": "Relationship, family, support, abuse, marital status",
                "Availability": "Available in project",
            },
            {
                "Dataset": "Uganda EPDS",
                "Rows": 14325,
                "Columns": 30,
                "Target": "No explicit PPD outcome",
                "Target_Type": "Prenatal EPDS items; derived total can be calculated",
                "Clinical_Lab_Features": "None",
                "Obstetric_Features": "Due date and pregnancy context",
                "Psychosocial_Features": "Demographics and location",
                "Availability": "Available in project; reference/research only",
            },
            {
                "Dataset": "NHANES laboratory files",
                "Rows": "Multiple files",
                "Columns": "Variable",
                "Target": "No PPD outcome",
                "Target_Type": "Not labeled",
                "Clinical_Lab_Features": "Vitamin D, vitamin B12, ferritin, TSH, T4",
                "Obstetric_Features": "Not in supplied laboratory files",
                "Psychosocial_Features": "Not in supplied laboratory files",
                "Availability": "Available; separate clinical laboratory research only",
            },
            {
                "Dataset": "Previously discussed 2,055-participant clinical dataset",
                "Rows": "Claimed 2055",
                "Columns": "Unverified",
                "Target": "Unverified",
                "Target_Type": "Outcome labels not present in project",
                "Clinical_Lab_Features": "Reported to include thyroid/ferritin; exact fields unavailable",
                "Obstetric_Features": "Reported to include obstetric variables",
                "Psychosocial_Features": "Reported to include psychosocial variables",
                "Availability": "Not available in project; source file and labels required",
            },
        ]
    )
    comparison.to_csv(OUT / "available_dataset_comparison.csv", index=False)

    feature_report = pd.DataFrame(
        {
            "Feature": features,
            "Role": ["Model input"] * len(features),
        }
    )
    feature_report.to_csv(OUT / "existing_random_forest_features.csv", index=False)

    missing_report = pd.DataFrame(
        [
            {
                "Variable": variable,
                "Exact_Column_Hits": ", ".join(hits) if hits else "None",
                "In_Existing_Model": variable.lower()
                in [feature.lower() for feature in features],
                "Status": "Missing from Bangladesh dataset and existing model"
                if not hits
                else "Present as a matching column name",
            }
            for variable, hits in clinical_hits.items()
        ]
    )
    missing_report.to_csv(OUT / "clinical_feature_availability.csv", index=False)

    report = [
        "# Stage 4 Dataset Comparison",
        "",
        "## Existing Random Forest",
        "",
        f"- Exact model feature count: {len(features)}",
        "- Exact model features:",
        *[f"  - `{feature}`" for feature in features],
        "",
        "The existing model uses 44 fields, including maternal age, pregnancy",
        "number, delivery, relationship, family/support and psychosocial fields.",
        "It does not use TSH, TPOAb, ferritin, vitamin D, fetal weight,",
        "hemoglobin or thyroid/cortisol laboratory measurements.",
        "",
        "## 2,055-participant clinical dataset",
        "",
        "No 2,055-participant clinical dataset file, dictionary or outcome-label",
        "file is present in the project or supplied downloads. The claim that it",
        "contains thyroid, ferritin and obstetric variables cannot be verified",
        "from source data.",
        "",
        "Required before a separate clinical model can be developed:",
        "",
        "- Original CSV/XLSX/data file.",
        "- Data dictionary with exact column names and units.",
        "- Outcome label file or exact outcome column.",
        "- Participant ID and data provenance.",
        "- Evidence of EPDS screening outcome derivation.",
        "- Confirmation of participant overlap and eligibility.",
        "",
        "## Conclusion",
        "",
        "Do not add TSH, TPOAb, ferritin or other laboratory fields to the",
        "existing Random Forest interface. They are absent from the model",
        "training features and would be out-of-scope inputs.",
        "",
        "A separate clinical-data model should only be proposed after the",
        "2,055-participant source and outcome labels are available. It must not",
        "merge with Bangladesh, Uganda or NHANES records.",
    ]
    (OUT / "dataset_comparison.md").write_text(
        "\n".join(report), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
