# PPD Screening Research Demonstration

This project provides an experimental Streamlit application for postpartum
depression screening research. It is not a diagnostic tool and must not replace
professional clinical assessment.

## Run

```powershell
python -m pip install -r requirements.txt
python -m streamlit run src/app.py
```

## Stage 4 modules

- Home dashboard
- Individual Random Forest prediction
- CSV batch prediction and download
- SHAP-based explainability
- Analytics dashboard
- Stage 3 model performance
- PDF report generation

Use [sample_csv_input.csv](sample_csv_input.csv) for a minimal eligible
batch-upload test.

## Tests

```powershell
python -m pytest -q tests/test_stage4.py
```

## Stage 4 privacy

- Form entries and uploaded CSVs are processed in memory.
- Do not enter direct identifiers or identifiable clinical records.
- The app does not persist patient submissions.
- Original source data and model artifacts remain in the project.

## Model limitations

- Baseline Random Forest selected during Stage 3.
- Experimental research screening support only.
- Limited held-out performance and substantial false-negative risk.
- Sixteen known source-label inconsistencies were retained unchanged.
- Trained on a single Bangladesh screening dataset.
- The model may not generalize to other populations or settings.

## Data

Only the Bangladesh source CSV is used for model training. Uganda EPDS,
NHANES, postpartum-cortisol and MIMIC-IV datasets remain separate research
sources and are not combined with patient records.
