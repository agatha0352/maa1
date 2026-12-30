from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from preprocessing import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    load_dataset,
)
from three_phase_data import (
    PHASE1_FEATURES,
    PHASE2_FEATURES,
    PHASE3_FEATURES,
    load_phase_frames,
)


ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "clinical_ppd_app"
DATASET = APP_DIR / "synthetic_ppd_clinical_dataset_1000.csv"
MODEL = APP_DIR / "models" / "clinical_ppd_model.joblib"
ENCODER = APP_DIR / "models" / "target_encoder.joblib"
RESULTS = APP_DIR / "model_results"
THREE_PHASE_RESULTS = APP_DIR / "three_phase_models" / "evaluation"


st.set_page_config(
    page_title="Clinical Biomarker PPD Screening Support",
    page_icon=":microscope:",
    layout="wide",
)

st.sidebar.title("Clinical Biomarker PPD")
page = st.sidebar.radio(
    "Page",
    [
        "Home",
        "Dataset Overview",
        "Model Training and Evaluation",
        "Clinical Data Prediction",
        "Three-Phase Longitudinal Research",
    ],
)

st.error(
    "EXPERIMENTAL RESEARCH PROTOTYPE: synthetic data only. Not a diagnostic "
    "system and not validated for clinical use."
)

frame = load_dataset(DATASET)

if page == "Home":
    st.title("Clinical Biomarker-Based PPD Screening Support")
    st.write(
        "This prototype investigates whether seven synthetic laboratory "
        "measurements are associated with three EPDS-derived screening categories."
    )
    st.subheader("Purpose")
    st.write(
        "The application is for software and machine-learning research. It "
        "does not diagnose postpartum depression or replace professional assessment."
    )
    st.subheader("Clinical inputs")
    st.write(", ".join(FEATURE_COLUMNS))
    st.subheader("Important limitation")
    st.write(
        "All values and outcomes in this dataset are synthetic. Real clinical "
        "validation requires a real clinical dataset with measured biomarkers "
        "and validated EPDS outcomes."
    )

elif page == "Dataset Overview":
    st.title("Dataset Overview")
    st.metric("Records", len(frame))
    st.metric("Columns", len(frame.columns))
    st.metric("Missing values", int(frame.isna().sum().sum()))
    st.metric("Duplicate rows", int(frame.duplicated().sum()))
    st.subheader("Data")
    st.dataframe(frame)
    st.subheader("Descriptive statistics")
    st.dataframe(frame.describe(include="all"))
    st.subheader("Target distribution")
    counts = frame[TARGET_COLUMN].value_counts()
    fig, ax = plt.subplots(figsize=(7, 4))
    counts.plot(kind="bar", ax=ax)
    ax.set_ylabel("Count")
    fig.tight_layout()
    st.pyplot(fig)
    st.subheader("Laboratory distributions")
    for column in FEATURE_COLUMNS:
        fig, ax = plt.subplots(figsize=(7, 3))
        sns.histplot(frame[column], kde=True, ax=ax)
        ax.set_title(column)
        fig.tight_layout()
        st.pyplot(fig)
    st.subheader("Correlation heatmap")
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        frame[FEATURE_COLUMNS].corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        ax=ax,
    )
    fig.tight_layout()
    st.pyplot(fig)

elif page == "Model Training and Evaluation":
    st.title("Model Training and Evaluation")
    comparison_path = RESULTS / "model_comparison.csv"
    if not comparison_path.exists():
        st.error("Model results are missing. Run model_training.py first.")
    else:
        comparison = pd.read_csv(comparison_path)
        st.dataframe(comparison)
        chart = comparison.set_index("Model")[["Accuracy", "Recall Macro", "F1 Macro"]]
        st.bar_chart(chart)
        st.subheader("Confusion matrices")
        import json

        matrices = json.loads(
            (RESULTS / "confusion_matrices.json").read_text(encoding="utf-8")
        )
        encoder = joblib.load(ENCODER)
        for model_name, matrix in matrices.items():
            st.write(model_name)
            fig, ax = plt.subplots(figsize=(6, 5))
            sns.heatmap(
                matrix,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=encoder.classes_,
                yticklabels=encoder.classes_,
                ax=ax,
            )
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            fig.tight_layout()
            st.pyplot(fig)

elif page == "Clinical Data Prediction":
    st.title("Clinical Data Prediction")
    if not MODEL.exists():
        st.error("Saved model is missing. Run model_training.py first.")
    else:
        model = joblib.load(MODEL)
        encoder = joblib.load(ENCODER)
        patient = {}
        columns = st.columns(2)
        for index, feature in enumerate(FEATURE_COLUMNS):
            column = columns[index % 2]
            with column:
                patient[feature] = st.number_input(
                    feature,
                    min_value=0.0,
                    value=float(frame[feature].median()),
                    step=0.01,
                    format="%.2f",
                )
        if st.button("Generate experimental prediction"):
            input_frame = pd.DataFrame([patient])
            probabilities = model.predict_proba(input_frame)[0]
            labels = encoder.inverse_transform(range(len(probabilities)))
            predicted = str(labels[int(probabilities.argmax())])
            st.success(f"Experimental predicted EPDS category: {predicted}")
            probability_frame = pd.DataFrame(
                {
                    "Category": [str(label) for label in labels],
                    "Probability": probabilities,
                }
            )
            st.bar_chart(probability_frame.set_index("Category"))
            st.warning(
                "This is an experimental demonstration based on synthetic data "
                "and is not a diagnosis."
            )

elif page == "Three-Phase Longitudinal Research":
    st.title("Three-Phase Longitudinal PPD Screening Research")
    st.error(
        "Synthetic-data research demonstration only. These outputs are not "
        "diagnoses or evidence of real-world clinical performance."
    )
    frames = load_phase_frames()
    phase_tab, train_tab, predict_tab, monitor_tab = st.tabs(
        ["Datasets", "Model Results", "Phase Predictions", "Longitudinal Monitoring"]
    )
    with phase_tab:
        st.subheader("Dataset overview")
        for name, frame in frames.items():
            with st.expander(name):
                st.write(f"Rows: {len(frame)} | Columns: {len(frame.columns)}")
                st.write(f"Missing values: {int(frame.isna().sum().sum())}")
                st.write(f"Duplicate participant IDs: {int(frame['Participant_ID'].duplicated().sum())}")
                st.dataframe(frame.head())
                target = (
                    "Future_EPDS_Result"
                    if name in ("phase1", "phase2")
                    else "EPDS_Result"
                    if name == "phase3"
                    else "EPDS_Result_Postpartum"
                )
                st.bar_chart(frame[target].value_counts())

    with train_tab:
        st.subheader("Experimental model comparison")
        for name in ("phase1", "phase2", "combined", "phase3"):
            path = THREE_PHASE_RESULTS / f"{name}_comparison.csv"
            if path.exists():
                st.write(name)
                st.dataframe(pd.read_csv(path))
            report_path = THREE_PHASE_RESULTS / f"{name}_classification_reports.json"
            if report_path.exists():
                import json

                reports = json.loads(report_path.read_text(encoding="utf-8"))
                for model_name, report in reports.items():
                    with st.expander(f"{name} - {model_name} classification report"):
                        st.json(report)
        st.caption(
            "The same participant-level 80/20 split was used across phases. "
            "Participant_ID was excluded from predictive features."
        )

    with predict_tab:
        st.subheader("Phase 1 first-trimester prediction")
        phase1_input = {}
        columns = st.columns(2)
        for index, feature in enumerate(PHASE1_FEATURES):
            with columns[index % 2]:
                phase1_input[feature] = st.number_input(
                    f"P1 {feature}",
                    value=float(frames["phase1"][feature].median()),
                    step=0.01,
                    format="%.2f",
                    key=f"p1_{feature}",
                )
        if st.button("Generate Phase 1 prediction"):
            model = joblib.load(
                APP_DIR / "three_phase_models" / "phase1_model.pkl"
            )
            encoder = joblib.load(
                APP_DIR / "three_phase_models" / "phase1_target_encoder.pkl"
            )
            probabilities = model.predict_proba(pd.DataFrame([phase1_input]))[0]
            labels = encoder.inverse_transform(range(len(probabilities)))
            predicted = str(labels[int(probabilities.argmax())])
            st.success(f"Experimental Phase 1 predicted future category: {predicted}")
            st.bar_chart(
                pd.DataFrame(
                    {"Category": labels, "Probability": probabilities}
                ).set_index("Category")
            )

        st.subheader("Phase 2 second-trimester prediction")
        phase2_input = {}
        columns = st.columns(2)
        for index, feature in enumerate(PHASE2_FEATURES):
            with columns[index % 2]:
                phase2_input[feature] = st.number_input(
                    f"P2 {feature}",
                    value=float(frames["phase2"][feature].median()),
                    step=0.01,
                    format="%.2f",
                    key=f"p2_{feature}",
                )
        if st.button("Generate Phase 2 prediction"):
            model = joblib.load(
                APP_DIR / "three_phase_models" / "phase2_model.pkl"
            )
            encoder = joblib.load(
                APP_DIR / "three_phase_models" / "phase2_target_encoder.pkl"
            )
            probabilities = model.predict_proba(pd.DataFrame([phase2_input]))[0]
            labels = encoder.inverse_transform(range(len(probabilities)))
            predicted = str(labels[int(probabilities.argmax())])
            st.success(f"Experimental Phase 2 predicted future category: {predicted}")
            st.bar_chart(
                pd.DataFrame(
                    {"Category": labels, "Probability": probabilities}
                ).set_index("Category")
            )

        st.subheader("Phase 3 postpartum prediction")
        phase3_input = {}
        columns = st.columns(2)
        for index, feature in enumerate(PHASE3_FEATURES):
            with columns[index % 2]:
                phase3_input[feature] = st.number_input(
                    f"P3 {feature}",
                    value=float(frames["phase3"][feature].median()),
                    step=0.01,
                    format="%.2f",
                    key=f"p3_{feature}",
                )
        actual_epds_score = st.number_input(
            "Actual postpartum EPDS score (research evaluation only)",
            min_value=0,
            max_value=30,
            value=0,
        )
        if st.button("Generate Phase 3 prediction"):
            model = joblib.load(
                APP_DIR / "three_phase_models" / "phase3_model.pkl"
            )
            encoder = joblib.load(
                APP_DIR / "three_phase_models" / "phase3_target_encoder.pkl"
            )
            probabilities = model.predict_proba(pd.DataFrame([phase3_input]))[0]
            labels = encoder.inverse_transform(range(len(probabilities)))
            predicted = str(labels[int(probabilities.argmax())])
            st.success(f"Experimental Phase 3 predicted category: {predicted}")
            st.write(f"Entered actual EPDS score: {actual_epds_score}")
            st.bar_chart(
                pd.DataFrame(
                    {"Category": labels, "Probability": probabilities}
                ).set_index("Category")
            )

    with monitor_tab:
        st.subheader("Participant-level longitudinal monitoring")
        participant_id = st.selectbox(
            "Participant_ID",
            frames["phase1"]["Participant_ID"].tolist(),
        )
        longitudinal = frames["longitudinal"]
        row = longitudinal[
            longitudinal["Participant_ID"] == participant_id
        ].iloc[0]
        st.write(row.to_frame("Value"))
        st.caption(
            "Predicted category changes are not evidence of actual depression "
            "status changes."
        )
