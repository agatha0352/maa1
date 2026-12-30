# Clinical Biomarker PPD Screening Research Prototype

This isolated Streamlit prototype uses the uploaded synthetic 1,000-record
dataset and only seven clinical laboratory inputs:

- TSH
- FT3
- FT4
- TPOAb
- Ferritin
- Vitamin D
- Haemoglobin

`EPDS_Score` is excluded from model inputs to prevent target leakage.
`EPDS_Result` is the target.

## Install

```powershell
cd "C:\Users\AGATHA\Desktop\maa sense"
python -m pip install -r clinical_ppd_app/requirements.txt
```

## Train

```powershell
python clinical_ppd_app/model_training.py
```

## Run

```powershell
python -m streamlit run clinical_ppd_app/app.py
```

## Scientific limitation

The dataset is completely synthetic. Predictions are experimental demonstrations
and are not clinically validated, diagnoses or evidence of real PPD detection.
