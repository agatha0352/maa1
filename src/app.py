from __future__ import annotations

from io import BytesIO
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from explainability import explain_prediction
from prediction import (
    PredictionUnavailableError,
    load_prediction_artifacts,
    predict_batch,
)
from report_generation import generate_prediction_pdf


ROOT = Path(__file__).resolve().parents[1]
MODEL_LIMITATIONS = [
    "Experimental research screening-support model; not a diagnostic tool.",
    "The model cannot diagnose or reliably detect postpartum depression.",
    "Test accuracy was 55.63%, with macro recall 51.24%, macro F1 51.23%, "
    "macro ROC-AUC 71.64%, and macro PR-AUC 56.59%.",
    "The training source contains 16 known inconsistent EPDS-result labels "
    "that were retained unchanged.",
    "The model was trained on one Bangladesh dataset and may not generalize.",
    "EPDS, PHQ-9 and target-derived fields were excluded to prevent leakage.",
    "A Low prediction does not confirm absence of PPD.",
    "Random Forest remains selected; XGBoost is preserved only for comparison.",
]


st.set_page_config(
    page_title="PPD Screening Research",
    page_icon=":hospital:",
    layout="wide",
)


def category_explanation() -> None:
    st.markdown(
        """
        - **Low**: supplied dataset screening category for EPDS 0-8.
        - **Medium**: supplied dataset screening category for EPDS 9-12.
        - **High**: supplied dataset screening category for EPDS 13-30.

        These categories are questionnaire-derived screening labels and are not
        confirmed clinical diagnoses.
        """
    )


try:
    model, encoder, feature_columns = load_prediction_artifacts()
except PredictionUnavailableError as exc:
    st.error(str(exc))
    st.stop()

st.sidebar.title("PPD Screening Research")
module = st.sidebar.radio(
    "Module",
    [
        "Home Dashboard",
        "Individual Prediction",
        "CSV Batch Prediction",
        "Prediction Explainability",
        "Analytics Dashboard",
        "Research Model Performance",
        "Report Generation",
    ],
)

st.error(
    "EXPERIMENTAL RESEARCH ONLY. This application does not diagnose postpartum "
    "depression and must not replace professional assessment."
)

if module == "Home Dashboard":
    st.title("Postpartum Depression Screening Support")
    st.write(
        "Research demonstration for three-class EPDS screening outcomes using "
        "a leakage-safe Random Forest baseline."
    )
    col1, col2, col3 = st.columns(3)
    col1.metric("Selected model", "Random Forest")
    col2.metric("Classes", "3")
    col3.metric("Research status", "Experimental")
    st.subheader("Three EPDS outcome categories")
    category_explanation()
    st.subheader("Privacy")
    st.write(
        "Uploaded and entered data are processed in memory and are not persisted "
        "by this application. Do not enter direct identifiers."
    )
    st.subheader("Selected model limitations")
    for limitation in MODEL_LIMITATIONS:
        st.markdown(f"- {limitation}")

elif module == "Individual Prediction":
    st.title("Individual Prediction")
    st.info(
        "Do not enter EPDS totals or EPDS/PHQ-9-derived fields. "
        "Complete eligible maternal and demographic fields."
    )
    patient: dict = {}
    columns = st.columns(2)
    for index, feature in enumerate(feature_columns):
        column = columns[index % 2]
        with column:
            if feature == "Age":
                patient[feature] = st.number_input(
                    "Age", min_value=18, max_value=60, value=30
                )
            elif feature == "Number of the latest pregnancy":
                patient[feature] = st.number_input(
                    feature, min_value=1, max_value=20, value=1
                )
            else:
                patient[feature] = st.text_input(feature, value="")
    if st.button("Generate screening prediction"):
        try:
            frame = pd.DataFrame([{c: patient[c] for c in feature_columns}])
            probabilities = model.predict_proba(frame)[0]
            labels = encoder.inverse_transform(range(len(probabilities)))
            predicted = str(labels[int(probabilities.argmax())])
            st.success(f"Predicted screening category: {predicted}")
            probability_frame = pd.DataFrame(
                {
                    "Category": [str(label) for label in labels],
                    "Probability": probabilities,
                }
            )
            st.plotly_chart(
                px.bar(
                    probability_frame,
                    x="Category",
                    y="Probability",
                    range_y=[0, 1],
                    title="Category probabilities",
                )
            )
            st.warning(
                "This is an experimental model estimate, not a diagnosis. "
                "Seek professional assessment for concerns or urgent safety issues."
            )
            st.session_state["latest_prediction"] = {
                "patient": patient,
                "probabilities": probability_frame,
                "predicted": predicted,
            }
        except Exception as exc:
            st.error(f"Prediction unavailable: {exc}")

elif module == "CSV Batch Prediction":
    st.title("CSV Batch Prediction")
    upload = st.file_uploader("Upload eligible maternal/demographic CSV", type=["csv"])
    if upload is not None:
        try:
            uploaded = pd.read_csv(upload)
            missing = [c for c in feature_columns if c not in uploaded.columns]
            if missing:
                st.error("Missing required columns: " + ", ".join(missing))
            else:
                invalid_numeric = {}
                for column in ("Age", "Number of the latest pregnancy"):
                    converted = pd.to_numeric(uploaded[column], errors="coerce")
                    invalid = converted.isna() & uploaded[column].notna()
                    invalid_numeric[column] = int(invalid.sum())
                if any(invalid_numeric.values()):
                    st.error(f"Invalid numeric values: {invalid_numeric}")
                else:
                    results = predict_batch(uploaded)
                    st.success(f"Predicted {len(results)} records.")
                    st.dataframe(results)
                    download = results.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "Download predictions CSV",
                        download,
                        file_name="ppd_batch_predictions.csv",
                        mime="text/csv",
                    )
                    st.session_state["batch_results"] = results
        except Exception as exc:
            st.error(f"CSV processing failed: {exc}")

elif module == "Prediction Explainability":
    st.title("Prediction Explainability")
    if "latest_prediction" not in st.session_state:
        st.info("Generate an individual prediction first.")
    else:
        patient = st.session_state["latest_prediction"]["patient"]
        frame = pd.DataFrame([{c: patient[c] for c in feature_columns}])
        contributions = explain_prediction(model, frame, feature_columns)
        if contributions:
            explanation = pd.DataFrame(
                contributions, columns=["Factor", "Relative importance"]
            )
            st.plotly_chart(
                px.bar(
                    explanation,
                    x="Relative importance",
                    y="Factor",
                    orientation="h",
                    title="Top relative feature contributions",
                )
            )
            st.dataframe(explanation)
        st.caption(
            "SHAP values indicate model associations and relative contribution. "
            "They do not prove medical causation."
        )

elif module == "Analytics Dashboard":
    st.title("Analytics Dashboard")
    results = st.session_state.get("batch_results")
    if results is None:
        st.info("Upload a CSV and generate batch predictions first.")
    else:
        counts = results["Predicted_Category"].value_counts()
        st.metric("Total records analysed", len(results))
        col1, col2, col3 = st.columns(3)
        col1.metric("Low", int(counts.get("Low", 0)))
        col2.metric("Medium", int(counts.get("Medium", 0)))
        col3.metric("High", int(counts.get("High", 0)))
        distribution = (counts / counts.sum() * 100).reset_index()
        distribution.columns = ["Category", "Percentage"]
        st.plotly_chart(
            px.pie(
                distribution,
                names="Category",
                values="Percentage",
                title="Predicted category distribution",
            )
        )
        st.caption("These are model predictions, not actual EPDS outcomes.")

elif module == "Research Model Performance":
    st.title("Research Model Performance")
    metrics = pd.DataFrame(
        [
            ("Accuracy", 55.63),
            ("Macro Recall", 51.24),
            ("Macro F1", 51.23),
            ("Macro ROC-AUC", 71.64),
            ("Macro PR-AUC", 56.59),
        ],
        columns=["Metric", "Percent"],
    )
    st.dataframe(metrics)
    confusion = pd.DataFrame(
        [[51, 9, 10], [9, 27, 16], [15, 12, 11]],
        index=["Actual High", "Actual Low", "Actual Medium"],
        columns=["Predicted High", "Predicted Low", "Predicted Medium"],
    )
    st.write("Held-out confusion matrix")
    st.dataframe(confusion)
    st.warning(
        "These test metrics describe aggregate research performance, not the "
        "accuracy of an individual prediction."
    )
    for limitation in MODEL_LIMITATIONS:
        st.markdown(f"- {limitation}")

elif module == "Report Generation":
    st.title("Research Report")
    if "latest_prediction" not in st.session_state:
        st.info("Generate an individual prediction first.")
    else:
        latest = st.session_state["latest_prediction"]
        pdf = generate_prediction_pdf(
            latest["patient"],
            latest["predicted"],
            latest["probabilities"],
            MODEL_LIMITATIONS,
        )
        st.download_button(
            "Download PDF report",
            pdf,
            file_name="ppd_research_prediction_report.pdf",
            mime="application/pdf",
        )
