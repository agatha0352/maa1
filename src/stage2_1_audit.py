from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ppd_bangladesh" / "PPD_dataset_v3.csv"
DICTIONARY = ROOT / "data" / "ppd_bangladesh" / "PPD_Data Dictionary_v3.csv"
OUT = ROOT / "stage_2_1_results"

TARGET = "EPDS Result"
SCORE = "EPDS Score"


def expected_epds(score: int) -> str:
    if score <= 8:
        return "Low"
    if score <= 12:
        return "Medium"
    return "High"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(DATA)
    dictionary = pd.read_csv(DICTIONARY)

    frame["_expected"] = frame[SCORE].map(expected_epds)
    inconsistent = frame[frame[TARGET] != frame["_expected"]].copy()
    if len(inconsistent) != 16:
        raise ValueError(f"Expected 16 inconsistent records, found {len(inconsistent)}")

    # Include boundary records that demonstrate the documented rules.
    boundary_rows = frame[
        frame[SCORE].isin([0, 8, 9, 12, 13])
    ].copy()
    boundary_rows = boundary_rows[
        (boundary_rows[SCORE] == 0)
        | (boundary_rows[SCORE] == 13)
        | (boundary_rows[TARGET] != boundary_rows["_expected"])
    ].head(4)
    audit = pd.concat([inconsistent, boundary_rows]).drop_duplicates(subset=["sr"])
    audit = audit[
        ["sr", SCORE, TARGET, "_expected"]
    ].rename(
        columns={
            "sr": "Record_ID",
            SCORE: "Original_EPDS_Score",
            TARGET: "Supplied_EPDS_Result",
            "_expected": "Expected_EPDS_Result",
        }
    )
    audit["Mapping_Status"] = [
        "Inconsistent" if supplied != expected else "Consistent"
        for supplied, expected in zip(
            audit["Supplied_EPDS_Result"], audit["Expected_EPDS_Result"]
        )
    ]
    audit["Inconsistency_Reason"] = [
        (
            f"EPDS score {score} is documented as {expected}, "
            f"but supplied label is {supplied}."
            if supplied != expected
            else "Score and supplied label follow the data dictionary."
        )
        for score, supplied, expected in zip(
            audit["Original_EPDS_Score"],
            audit["Supplied_EPDS_Result"],
            audit["Expected_EPDS_Result"],
        )
    ]
    audit["Recommended_Action"] = [
        (
            "Do not auto-correct. Retain only if a source-author-approved "
            "rule or documented exception is provided; otherwise exclude "
            "from Stage 3 until clarified."
            if status == "Inconsistent"
            else "Retain as a boundary example; no correction indicated."
        )
        for status in audit["Mapping_Status"]
    ]
    audit["Evidence_or_Documentation"] = (
        "PPD_Data Dictionary_v3.csv: EPDS Result = Low (0-8), "
        "Medium (9-12), High (13-30); supplied file contains the score "
        "and label. No accompanying research paper was present in the "
        "Bangladesh ZIP."
    )
    audit.to_csv(OUT / "outcome_mapping_audit.csv", index=False)

    dictionary_rows = dictionary[
        dictionary["Column Name"].isin([SCORE, TARGET])
    ][["Column Name", "Description", "Response Options", "Remarks"]]

    analysis = [
        "# Outcome Mapping Analysis",
        "",
        "## Source documentation",
        "",
        "The Bangladesh ZIP contains `PPD_dataset_v3.csv`, "
        "`PPD_Data Dictionary_v3.csv`, and no accompanying research paper.",
        "",
        "The supplied dictionary defines:",
        "",
        "- `EPDS Score`: sum of EPDS items 1-10, each scored 0-3.",
        "- `EPDS Result`: Low (0-8), Medium (9-12), High (13-30).",
        "- The result categories are screening-based analytic categories for ML "
        "classification and are not clinical diagnoses.",
        "",
        "## Audit result",
        "",
        f"- Rows in dataset: {len(frame)}",
        f"- Inconsistent mapping rows: {len(inconsistent)}",
        f"- Inconsistent records: {inconsistent['sr'].tolist()}",
        "",
        "The audit reproduces exactly 16 inconsistent records:",
        "",
        *[
            f"- Record {int(row.sr)}: EPDS {int(row[SCORE])}, supplied "
            f"`{row[TARGET]}`, expected `{row['_expected']}`."
            for _, row in inconsistent.iterrows()
        ],
        "",
        "## Rule verification",
        "",
        "The dictionary, not an external assumption, is the evidence used for "
        "expected labels. The 16 records violate that documented rule.",
        "",
        "No external research paper or source-author mapping was available in "
        "the supplied Bangladesh package, so no alternative threshold convention "
        "can be verified.",
        "",
        "## Possible causes",
        "",
        "- Incorrect category assignment is supported by the 16 boundary violations.",
        "- Data entry errors are possible, particularly 14 score-9 records labeled Low.",
        "- Missing EPDS scores are not the cause; every audited record has a score.",
        "- Different scoring conventions cannot be confirmed because no external "
        "paper or alternative source rule is available.",
        "- Unclear documentation is not the primary issue for the rule itself; "
        "the dictionary is explicit. The source of the 16 incorrect assignments "
        "remains unclear.",
        "",
        "No label was modified or corrected.",
    ]
    (OUT / "outcome_mapping_analysis.md").write_text(
        "\n".join(analysis), encoding="utf-8"
    )

    missing = pd.DataFrame(
        {
            "Column": frame.columns,
            "Missing_Count": frame.isna().sum().values,
            "Missing_Percentage": (frame.isna().mean() * 100).round(3).values,
            "Data_Type": frame.dtypes.astype(str).values,
        }
    )
    missing = missing[missing["Column"] != "_expected"].sort_values(
        "Missing_Percentage", ascending=False
    )
    missing.to_csv(OUT / "missing_value_assessment.csv", index=False)

    missing_md = [
        "# Missing Value Assessment",
        "",
        "No imputation or record removal was performed.",
        "",
        "## Columns with missing values",
        "",
        *[
            f"- `{row.Column}`: {int(row.Missing_Count)} "
            f"({row.Missing_Percentage:.3f}%)."
            for _, row in missing[missing["Missing_Count"] > 0].iterrows()
        ],
        "",
        "## Excessive-missingness candidates",
        "",
        "- `Addiction`: 98.625% missing.",
        "- `History of pregnancy loss`: 76.625% missing.",
        "- `Disease before pregnancy`: 73.5% missing.",
        "- `Current monthly income`: 65.625% missing.",
        "- `Age of immediate older children`: 64.625% missing.",
        "- `Monthly income before latest pregnancy`: 54.625% missing.",
        "- `Diseases during pregnancy`: 46.375% missing.",
        "",
        "These columns should not be automatically excluded; their clinical/"
        "survey meaning and modeling prevalence must be assessed in Stage 3. "
        "High missingness may make some unsuitable unless retention is justified.",
        "",
        "## Target missingness",
        "",
        f"- `{TARGET}` missing: {int(frame[TARGET].isna().sum())}.",
        "",
    ]
    (OUT / "missing_value_assessment.md").write_text(
        "\n".join(missing_md), encoding="utf-8"
    )

    epds_item_columns = [
        c
        for c in frame.columns
        if c.startswith("You have ")
        or c
        in {
            "Little interest or pleasure in doing things",
            "Feeling down, depressed, or hopeless",
            "Trouble falling or staying asleep, or sleeping too much",
            "Feeling tired or having little energy",
            "Poor appetite or overeating",
            "Feeling bad about yourself or that you are a failure or have let yourself or your family down",
            "rouble concentrating on things",
            "Moving or speaking or restlessness",
            "Thoughts that you would be better off dead, or of hurting yourself",
            "The thought of harming yourself has occurred ",
        }
    ]
    leakage_columns = (
        [SCORE, TARGET, "PHQ9 Score", "PHQ9 Result"]
        + epds_item_columns
    )
    leakage = pd.DataFrame(
        {
            "Column": leakage_columns,
            "Reason": [
                "Directly determines EPDS Result."
                if c == SCORE
                else "Target variable."
                if c == TARGET
                else "Derived or direct depression-screening information; "
                "potential target leakage."
                for c in leakage_columns
            ],
        }
    )
    leakage.to_csv(OUT / "data_leakage_assessment.csv", index=False)

    leakage_md = [
        "# Data Leakage Assessment",
        "",
        "## Outcome-derived information",
        "",
        f"- `{SCORE}` directly determines `{TARGET}` and must not be a predictor.",
        "- All EPDS item columns determine `EPDS Score` and must not be predictors.",
        "- `PHQ9 Score` and `PHQ9 Result` are alternative depression-screening "
        "scores and may leak the same underlying outcome construct.",
        "- `PHQ9` item responses are also questionnaire-derived depression "
        "information and should not be predictors for this target.",
        "",
        "## Identifier",
        "",
        "- `sr` is an identifier and must be excluded.",
        "",
        "## Genuine candidate predictors",
        "",
        "Candidate features are non-outcome maternal, social, household, "
        "pregnancy, relationship and demographic fields. Their suitability "
        "must still be assessed for relevance, missingness and leakage.",
        "",
        "No EPDS or PHQ-9-derived field should be included in the model "
        "targeting `EPDS Result`.",
        "",
    ]
    (OUT / "data_leakage_assessment.md").write_text(
        "\n".join(leakage_md), encoding="utf-8"
    )

    conclusion = [
        "# Stage 2.1 Conclusion",
        "",
        "## Final decision: C. Not ready",
        "",
        "The dataset is not ready to proceed to Stage 3 because 16 outcome "
        "labels conflict with the explicit mapping in the supplied data dictionary.",
        "",
        "Reasons:",
        "",
        "- Fourteen score-9 records are labeled Low instead of Medium.",
        "- One score-8 record is labeled Medium instead of Low.",
        "- One score-12 record is labeled High instead of Medium.",
        "- No source-author research paper or alternative verified mapping is "
        "present in the supplied Bangladesh package.",
        "- Missing scores are not the cause: all 16 records have EPDS scores.",
        "- The package does not establish whether these are data-entry errors, "
        "category-assignment errors or intentional exceptions.",
        "",
        "The dataset remains suitable for screening research if the labels are "
        "clarified or a documented, approved handling approach is established. "
        "It must not be described as clinician-confirmed PPD.",
        "",
        "## Required before Stage 3",
        "",
        "Obtain source-author clarification for the 16 labels or approve a "
        "documented policy for them. No automatic correction is recommended.",
        "",
        "## Approval gate",
        "",
        "Do not proceed to Stage 3 until the user reviews these findings and "
        "approves the next action.",
    ]
    (OUT / "stage_2_1_conclusion.md").write_text(
        "\n".join(conclusion), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
