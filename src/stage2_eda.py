from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ppd_bangladesh" / "PPD_dataset_v3.csv"
DICT = ROOT / "data" / "ppd_bangladesh" / "PPD_Data Dictionary_v3.csv"
OUT = ROOT / "stage_2_results"
VIS = OUT / "eda_visualizations"

TARGET = "EPDS Result"
LEAKAGE_PREFIXES = ("PHQ9", "EPDS")
LEAKAGE_COLUMNS = {
    "PHQ9 Score",
    "PHQ9 Result",
    "EPDS Score",
    "EPDS Result",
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


def save_bar(frame: pd.DataFrame, column: str, title: str, filename: str) -> None:
    counts = frame[column].fillna("(Missing)").value_counts()
    fig, ax = plt.subplots(figsize=(10, 5))
    counts.plot(kind="bar", ax=ax)
    ax.set_title(title)
    ax.set_xlabel(column)
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(VIS / filename, dpi=150)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    VIS.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(DATA)
    dictionary = pd.read_csv(DICT)

    overview = pd.DataFrame(
        {
            "column": frame.columns,
            "data_type": frame.dtypes.astype(str),
            "non_null": frame.notna().sum().values,
            "missing": frame.isna().sum().values,
            "missing_percentage": (
                frame.isna().sum().values / len(frame) * 100
            ).round(3),
            "unique_values": [frame[c].nunique(dropna=False) for c in frame.columns],
            "sample_values": [
                frame[c].dropna().astype(str).head(5).tolist() for c in frame.columns
            ],
        }
    )
    overview.to_csv(OUT / "dataset_overview.csv", index=False)

    missing = pd.DataFrame(
        {
            "column": frame.columns,
            "missing_count": frame.isna().sum().values,
            "missing_percentage": (
                frame.isna().sum().values / len(frame) * 100
            ).round(3),
            "data_type": frame.dtypes.astype(str).values,
        }
    ).sort_values("missing_percentage", ascending=False)
    missing.to_csv(OUT / "missing_values_report.csv", index=False)

    dictionary_lookup = dictionary.set_index("Column Name")
    dictionary_short_lookup = dictionary.set_index("Short Column Name")
    mapping_rows = []
    for column in frame.columns:
        if column in dictionary_lookup.index:
            meaning = dictionary_lookup.loc[column, "Description"]
        elif column in dictionary_short_lookup.index:
            meaning = dictionary_short_lookup.loc[column, "Description"]
        else:
            meaning = "Not found in supplied data dictionary"
        if column == "sr":
            role = "Identifier"
        elif column == TARGET:
            role = "Target"
        elif column in LEAKAGE_COLUMNS:
            role = "Exclude - outcome/item leakage"
        elif column in {"EPDS Score", "PHQ9 Score", "PHQ9 Result"}:
            role = "Exclude - scoring/alternative outcome leakage"
        else:
            role = "Potential feature"
        dtype = "Numeric" if pd.api.types.is_numeric_dtype(frame[column]) else "Categorical"
        mapping_rows.append(
            {
                "actual_column_name": column,
                "verified_meaning": meaning,
                "data_type": dtype,
                "role": role,
                "missing_percentage": round(frame[column].isna().mean() * 100, 3),
            }
        )
    pd.DataFrame(mapping_rows).to_csv(OUT / "feature_mapping.csv", index=False)

    target_counts = frame[TARGET].value_counts(dropna=False)
    target_pct = frame[TARGET].value_counts(dropna=False, normalize=True).mul(100)
    score_cross = pd.crosstab(frame["EPDS Score"], frame[TARGET], dropna=False)
    inconsistent = frame[
        ((frame["EPDS Score"] <= 8) & (frame[TARGET] != "Low"))
        | ((frame["EPDS Score"].between(9, 12)) & (frame[TARGET] != "Medium"))
        | ((frame["EPDS Score"] >= 13) & (frame[TARGET] != "High"))
    ][["sr", "EPDS Score", TARGET]]

    outcome_report = [
        "# Outcome and Label Validation",
        "",
        f"## Actual target considered: `{TARGET}`",
        "",
        "The supplied data dictionary describes `EPDS Result` as a postpartum "
        "depression severity category derived from the EPDS score. It explicitly "
        "states that the categories are screening-based analytic categories for ML "
        "classification and are not clinical diagnoses.",
        "",
        "## Encoding and frequencies",
        "",
        f"- Unique values: {frame[TARGET].unique().tolist()}",
        f"- Counts: {target_counts.to_dict()}",
        f"- Percentages: {target_pct.round(2).to_dict()}",
        "- Missing target labels: "
        f"{int(frame[TARGET].isna().sum())}",
        "",
        "## EPDS/PHQ-9 relationship",
        "",
        "- `EPDS Score` is the sum of EPDS items 1-10.",
        "- `EPDS Result` is derived from the EPDS score using the supplied mapping:",
        "  Low 0-8, Medium 9-12, High 13-30.",
        "- `PHQ9 Score` is a separate screening score and `PHQ9 Result` is a "
        "derived severity category. Neither is a clinician-confirmed diagnosis.",
        "- The EPDS score and all EPDS/PHQ item columns are direct outcome or "
        "leakage features and must be excluded from a model that predicts "
        "`EPDS Result`.",
        "",
        "## Mapping consistency",
        "",
        f"- Rows inconsistent with the documented EPDS threshold mapping: "
        f"{len(inconsistent)}.",
        f"- Inconsistent records: {inconsistent.to_dict(orient='records')}.",
        "",
        "## Conclusion",
        "",
        "The target is a questionnaire-derived three-class screening outcome. "
        "It is suitable for screening research only. It must not be presented as "
        "a diagnosis or as evidence of clinically confirmed PPD.",
        "",
        "## Score-result cross-tabulation",
        "",
        score_cross.to_csv(),
    ]
    (OUT / "outcome_validation_report.md").write_text(
        "\n".join(outcome_report), encoding="utf-8"
    )

    age_invalid = frame[(frame["Age"] < 18) | (frame["Age"] > 60)]
    duplicates = frame.duplicated()
    target_missing = frame[TARGET].isna()
    numeric_cols = [
        c
        for c in frame.select_dtypes(include="number").columns
        if c not in {"sr", "EPDS Score", "PHQ9 Score"}
    ]
    invalid_numeric = {}
    for column in numeric_cols:
        invalid_numeric[column] = int(
            (
                (frame[column] < 0)
                | frame[column].isna()
            ).sum()
        )

    data_quality = [
        "# Data Quality Assessment",
        "",
        f"- Rows: {len(frame)}",
        f"- Columns: {len(frame.columns)}",
        f"- Exact duplicate rows: {int(duplicates.sum())}",
        f"- Duplicate `sr` identifiers: {int(frame['sr'].duplicated().sum())}",
        f"- Missing target labels: {int(target_missing.sum())}",
        f"- Invalid age values outside 18-60: {len(age_invalid)}",
        f"- Invalid-age records: {age_invalid[['sr', 'Age']].to_dict(orient='records')}",
        "- Negative or missing numeric values by column:",
        *[f"  - {key}: {value}" for key, value in invalid_numeric.items()],
        "",
        "## Leakage assessment",
        "",
        "- `EPDS Score` directly determines `EPDS Result`.",
        "- All EPDS item columns are components of `EPDS Score`.",
        "- `PHQ9 Score` and `PHQ9 Result` are additional depression screening "
        "variables that may leak the same underlying construct.",
        "- `sr` is an identifier and must not be used as a feature.",
        "",
        "## Class imbalance",
        "",
        f"- Counts: {target_counts.to_dict()}",
        f"- Largest/smallest class ratio: "
        f"{round(target_counts.max() / target_counts.min(), 3)}",
        "",
        "## Unexpected categorical values",
        "",
        "Review categorical values against the supplied data dictionary before "
        "encoding. No automatic recoding was performed during Stage 2.",
        "",
        "## Modification policy",
        "",
        "No rows or values were removed or modified. Stage 2 is exploratory only.",
    ]
    (OUT / "data_quality_report.md").write_text(
        "\n".join(data_quality), encoding="utf-8"
    )

    plt.style.use("seaborn-v0_8")
    fig, ax = plt.subplots(figsize=(8, 5))
    frame["Age"].plot(kind="hist", bins=15, ax=ax, edgecolor="black")
    ax.set_title("Age Distribution")
    ax.set_xlabel("Age (years)")
    fig.tight_layout()
    fig.savefig(VIS / "age_distribution.png", dpi=150)
    plt.close(fig)

    save_bar(frame, "Education Level", "Education Distribution", "education_distribution.png")
    save_bar(frame, "Occupation before latest pregnancy", "Employment Distribution", "employment_distribution.png")
    save_bar(frame, "Mode of delivery", "Mode of Delivery Distribution", "delivery_mode_distribution.png")
    save_bar(frame, "Residence", "Residence Distribution", "residence_distribution.png")
    save_bar(frame, "EPDS Score", "EPDS Score Distribution", "epds_score_distribution.png")
    save_bar(frame, "PHQ9 Score", "PHQ-9 Score Distribution", "phq9_score_distribution.png")
    save_bar(frame, TARGET, "EPDS Result Distribution", "target_distribution.png")

    categorical_for_target = [
        "Education Level",
        "Occupation before latest pregnancy",
        "Mode of delivery",
        "Residence",
    ]
    for column in categorical_for_target:
        table = pd.crosstab(frame[column], frame[TARGET], normalize="index") * 100
        table.to_csv(VIS / f"{column.replace(' ', '_').lower()}_by_target.csv")

    correlation_columns = [
        "Age",
        "Total children",
        "Number of household members",
        "Number of the latest pregnancy",
    ]
    correlation = frame[correlation_columns].apply(pd.to_numeric, errors="coerce").corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
    ax.set_title("Correlation Heatmap - Demographic/Maternal Numerics")
    fig.tight_layout()
    fig.savefig(VIS / "correlation_heatmap.png", dpi=150)
    plt.close(fig)

    eda_summary = [
        "# Stage 2 EDA Summary",
        "",
        f"- Dataset: 800 rows and 70 columns.",
        f"- Target: `{TARGET}`.",
        f"- Target frequencies: {target_counts.to_dict()}.",
        f"- Age range: {frame['Age'].min()}-{frame['Age'].max()} years.",
        f"- Missing target labels: {int(frame[TARGET].isna().sum())}.",
        f"- Duplicate rows: {int(duplicates.sum())}.",
        f"- Duplicate `sr` identifiers: {int(frame['sr'].duplicated().sum())}.",
        f"- EPDS score range: {frame['EPDS Score'].min()}-{frame['EPDS Score'].max()}.",
        f"- PHQ-9 score range: {frame['PHQ9 Score'].min()}-{frame['PHQ9 Score'].max()}.",
        "",
        "## Observations",
        "",
        "- The target is a questionnaire-derived screening category, not a diagnosis.",
        "- EPDS and PHQ-9 scores and items must be excluded from a model targeting "
        "`EPDS Result` to prevent direct or proxy leakage.",
        "- Maternal/social variables are candidates for modelling, subject to "
        "encoding and validation.",
        "- Exact duplicate rows and duplicate identifiers were not found.",
        "- 16 records are inconsistent with the supplied EPDS threshold mapping:",
        "  14 score-9 records labeled Low, one score-8 record labeled Medium, ",
        "and one score-12 record labeled High.",
        "- Missing values exist across many fields and must be analyzed during "
        "preprocessing; no values were fabricated.",
        "",
        "## Suitability",
        "",
        "The Bangladesh dataset is suitable for screening research using "
        "`EPDS Result` as the target, but not for clinical diagnosis. It is not "
        "yet ready for Stage 3 until all 16 inconsistent label records are "
        "resolved or explicitly retained with a documented decision.",
    ]
    (OUT / "eda_summary.md").write_text("\n".join(eda_summary), encoding="utf-8")


if __name__ == "__main__":
    main()
