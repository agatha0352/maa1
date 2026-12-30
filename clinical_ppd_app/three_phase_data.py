from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "datasets"

PHASE1_FEATURES = [
    "Maternal_Age_years",
    "Pre_pregnancy_BMI_kg_m2",
    "Gestational_Week",
    "TSH_mIU_L",
    "FT3_pg_mL",
    "FT4_ng_dL",
    "TPOAb_IU_mL",
    "Ferritin_ng_mL",
    "VitaminD_ng_mL",
    "Haemoglobin_g_dL",
    "Systolic_BP_mmHg",
    "Diastolic_BP_mmHg",
    "Fasting_Glucose_mg_dL",
]
PHASE2_FEATURES = PHASE1_FEATURES
PHASE3_FEATURES = [
    "Maternal_Age_years",
    "Pre_pregnancy_BMI_kg_m2",
    "Postpartum_Days_at_Assessment",
    "Haemoglobin_g_dL",
    "Systolic_BP_mmHg",
    "Diastolic_BP_mmHg",
    "Fasting_Glucose_mg_dL",
]


def load_phase_frames() -> dict[str, pd.DataFrame]:
    return {
        "phase1": pd.read_csv(
            DATA_DIR / "synthetic_ppd_phase1_first_trimester_1000.csv"
        ),
        "phase2": pd.read_csv(
            DATA_DIR / "synthetic_ppd_phase2_second_trimester_1000.csv"
        ),
        "phase3": pd.read_csv(
            DATA_DIR / "synthetic_ppd_phase3_postpartum_1000.csv"
        ),
        "longitudinal": pd.read_csv(
            DATA_DIR / "synthetic_ppd_longitudinal_all_phases_1000.csv"
        ),
    }


def validate_phase_frames(frames: dict[str, pd.DataFrame]) -> list[str]:
    errors = []
    ids = [set(frames[name]["Participant_ID"]) for name in ("phase1", "phase2", "phase3")]
    if not (ids[0] == ids[1] == ids[2]):
        errors.append("Participant IDs are not identical across the three phase files")
    for name in ("phase1", "phase2", "phase3"):
        if frames[name].isna().sum().sum():
            errors.append(f"{name} contains missing values")
        if frames[name].duplicated("Participant_ID").any():
            errors.append(f"{name} contains duplicate Participant_ID values")
    return errors


def combined_features(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    phase1 = frames["phase1"].copy()
    phase2 = frames["phase2"].copy()
    phase1 = phase1.rename(
        columns={column: f"T1_{column}" for column in PHASE1_FEATURES}
    )
    phase2 = phase2.rename(
        columns={column: f"T2_{column}" for column in PHASE2_FEATURES}
    )
    return phase1.merge(
        phase2,
        on="Participant_ID",
        how="inner",
        suffixes=("", "_phase2"),
    )
