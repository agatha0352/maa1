from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def inspect_xpt(path: Path) -> dict:
    frame = pd.read_sas(path, format="xport", encoding="utf-8")
    numeric_summary = {}
    for column in frame.columns:
        series = frame[column]
        if pd.api.types.is_numeric_dtype(series):
            numeric_summary[str(column)] = {
                "minimum": None if series.dropna().empty else float(series.min()),
                "median": None if series.dropna().empty else float(series.median()),
                "maximum": None if series.dropna().empty else float(series.max()),
                "missing": int(series.isna().sum()),
                "non_missing": int(series.notna().sum()),
            }
    return {
        "file": path.name,
        "rows": int(len(frame)),
        "columns": [str(column) for column in frame.columns],
        "duplicate_rows": int(frame.duplicated().sum()),
        "duplicate_seqn": int(frame.duplicated(subset=["SEQN"]).sum())
        if "SEQN" in frame
        else None,
        "seqn_min": None if "SEQN" not in frame else float(frame["SEQN"].min()),
        "seqn_max": None if "SEQN" not in frame else float(frame["SEQN"].max()),
        "numeric_summary": numeric_summary,
    }


def build_report() -> None:
    inspections = [
        inspect_xpt(path)
        for path in sorted(DATA_DIR.glob("*.xpt"))
    ]
    (PROJECT_ROOT / "dataset_availability_stage1.json").write_text(
        json.dumps(inspections, indent=2),
        encoding="utf-8",
    )

    sections = [
        "# Stage 1 Dataset Availability Report",
        "",
        "Date: 2026-12-30",
        "",
        "## Important Stage 1 conclusion",
        "",
        "The four supplied files are NHANES laboratory files. They contain laboratory "
        "measurements only and no PPD outcome, EPDS, PHQ-9, GAD-7, pregnancy/postpartum "
        "status, or participant demographic/psychological variables. They are suitable "
        "only for exploratory laboratory feature analysis or for joining to other NHANES "
        "files from the same survey cycle and with the same SEQN. They are not labeled "
        "PPD training examples.",
        "",
        "No reliable three-class PPD model can be trained until a compatible, "
        "defensibly labeled PPD dataset is available.",
        "",
        "## Cycle caution",
        "",
        "The filename suffixes indicate different NHANES cycles. SEQN values are not "
        "globally unique across cycles. Do not merge these files without confirming "
        "their official survey cycle; only link records within the same cycle.",
        "",
        "## Provided files",
        "",
    ]

    for inspection in inspections:
        sections.extend(
            [
                f"### {inspection['file']}",
                "",
                f"- Rows: {inspection['rows']}",
                f"- Columns: {len(inspection['columns'])}",
                f"- Exact columns: {', '.join(inspection['columns'])}",
                f"- Duplicate SEQN rows: {inspection['duplicate_seqn']}",
                "- Candidate PPD labels: none",
                "- Candidate psychological scores: none",
                "",
            ]
        )
        for column, summary in inspection["numeric_summary"].items():
            sections.append(
                f"- {column}: min={summary['minimum']}, median={summary['median']}, "
                f"max={summary['maximum']}, missing={summary['missing']}"
            )
        sections.append("")

    sections.extend(
        [
                "## Laboratory measurement mapping",
                "",
                "- B12_D.xpt: LBXB12 = vitamin B12 (pg/mL); LBDB12SI = vitamin B12 "
                "(pmol/L).",
                "- FERTIN_L.xpt: LBXFER = ferritin (ng/mL); LBDFERSI = ferritin "
                "(ug/L).",
                "- LAB18T4.xpt: LBXT4 = thyroxine/T4 (ug/dL); LBDT4SI = T4 "
                "(nmol/L); LBXTSH = thyroid-stimulating hormone (uIU/mL).",
                "- VID_G.xpt: LBXVIDMS = vitamin D 25OHD2+25OHD3 (nmol/L); "
                "LBXVD2MS = 25OHD2 (nmol/L); LBXVD3MS = 25OHD3 (nmol/L); "
                "LBXVE3MS = epi-25OHD3 (nmol/L).",
                "",
            "## Data files still required",
            "",
            "### PPD training candidates",
            "",
            "- Bangladesh Postpartum Depression Dataset: place original CSV/XLSX "
            "files in `data/ppd_bangladesh/`.",
            "- Uganda EPDS Dataset: place original CSV/XLSX files in "
            "`data/ppd_uganda/`.",
            "- Postpartum Cortisol Dataset: place original files in "
            "`data/postpartum_cortisol/`; verify confirmed PPD labels and participant "
            "overlap.",
            "",
            "### NHANES support files",
            "",
            "- Download demographic, pregnancy, and postpartum/depression questionnaire "
            "files for the exact cycle of each laboratory file.",
            "- Join only within one cycle using SEQN, retaining source-cycle metadata.",
            "",
            "### Optional clinical source",
            "",
            "- MIMIC-IV: place only approved/exported CSV files in `data/mimic_iv/`. "
            "Access is controlled and may require PhysioNet credentialing and a "
            "data-use agreement.",
            "",
            "## Stage 1 result",
            "",
            "- Actual NHANES laboratory columns are recorded.",
            "- The NHANES files contain no PPD label or three-class outcome.",
            "- No patient records should be linked across unrelated datasets.",
            "- Missing values must not be fabricated.",
            "- No model training should occur until defensible labeled PPD data is available.",
            "",
        ]
    )

    bangladesh = pd.read_csv(
        DATA_DIR / "ppd_bangladesh" / "PPD_dataset_v3.csv"
    )
    uganda = pd.read_csv(DATA_DIR / "ppd_uganda" / "records.csv")
    uganda_epds = uganda[[f"q{i}" for i in range(1, 11)]].sum(axis=1)

    sections.extend(
        [
            "## Supplied PPD/EPDS datasets",
            "",
            "### Bangladesh PPD dataset",
            "",
            f"- File: `PPD_dataset_v3.csv`; rows: {len(bangladesh)}; columns: "
            f"{len(bangladesh.columns)}.",
            "- Exact outcome columns: `PHQ9 Score`, `PHQ9 Result`, `EPDS Score`, "
            "`EPDS Result`.",
            "- The file contains postpartum context fields, including `Age of "
            "newborn`; there are 800 rows and no duplicate rows.",
            "- EPDS score range: 0-30; no missing EPDS scores.",
            "- Dataset-provided EPDS outcome counts: "
            f"{bangladesh['EPDS Result'].value_counts().to_dict()}.",
            "- The supplied EPDS result mapping is predominantly: Low 0-8, "
            "Medium 9-12, High 13-30. One score-12 record is labeled High; "
            "validate this inconsistency against the source/data dictionary "
            "before training.",
            "- PHQ-9 scores and six-level PHQ-9 results are also present.",
            "- No thyroid, cortisol, ferritin, hemoglobin, vitamin B12, or "
            "vitamin D laboratory measurements are present.",
            "",
            f"- Exact columns: {', '.join(map(str, bangladesh.columns))}.",
            "",
            "### Uganda EPDS dataset",
            "",
            f"- File: `records.csv`; rows: {len(uganda)}; columns: "
            f"{len(uganda.columns)}.",
            "- Exact EPDS item columns: q1-q10; all 10 items are complete.",
            "- No explicit PPD diagnosis or EPDS outcome column is present.",
            "- Summing q1-q10 yields EPDS totals with range "
            f"{int(uganda_epds.min())}-{int(uganda_epds.max())}; no missing totals.",
            "- The file is prenatal (it includes due date and has no postpartum "
            "interval or postpartum diagnosis), so it should not be treated as "
            "confirmed postpartum depression outcome data.",
            "- No thyroid, cortisol, ferritin, hemoglobin, vitamin B12, or "
            "vitamin D laboratory measurements are present.",
            "",
            f"- Exact columns: {', '.join(map(str, uganda.columns))}.",
            "",
            "## Stage 1 training suitability",
            "",
            "- The Bangladesh dataset is the only supplied dataset containing "
            "both EPDS measurements and a dataset-provided three-class EPDS "
            "outcome; it is the only immediate candidate for three-class screening "
            "model training, subject to data-quality and mapping validation.",
            "- The Uganda dataset provides prenatal EPDS screening features but "
            "not a confirmed PPD outcome. It may support EPDS distribution "
            "analysis or, only after a documented clinically defensible outcome "
            "strategy, compatible outcome modeling.",
            "- NHANES laboratory files have no PPD labels and must not be used as "
            "labeled PPD training examples.",
            "- Do not merge Bangladesh and Uganda participants: no shared "
            "participant identity or evidence of overlap exists.",
            "",
        ]
    )
    (DATA_DIR / "dataset_availability_report.md").write_text(
        "\n".join(sections),
        encoding="utf-8",
    )


if __name__ == "__main__":
    build_report()
