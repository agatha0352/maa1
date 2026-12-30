# Stage 3: Preprocessing and Model Development

## Data handling

- Original Bangladesh CSV was read without modification.
- 16 inconsistent outcome records were retained and flagged.
- No source-author-confirmed correction was applied.
- Participant split occurred before preprocessing using an 80/20 
stratified train-test split.
- Numerical missing values were median-imputed and scaled.
- Categorical missing values were mode-imputed and one-hot encoded.

## Leakage exclusions

- `EPDS Score`, `EPDS Result`, EPDS items and PHQ-9 items/scores/results were excluded.
- PHQ-2 depression items were excluded as proxy depression outcome information.
- `sr` was excluded as an identifier.

## Outcome

- Target: `EPDS Result`.
- Classes: Low, Medium, High.
- Target is a questionnaire-derived screening category, not a diagnosis.

## Models

- Logistic Regression
- Random Forest
- XGBoost
- Support Vector Machine

Models were compared with five-fold stratified cross-validation and held-out test metrics.

## Approved inconsistency handling

- All 16 records remain unchanged.
- `known_inconsistent_records.csv` preserves the original label and documents the inconsistency.
- Performance interpretation must consider these source inconsistencies.

## Sensitivity analysis

A sensitivity run using Random Forest was completed with the 16 
inconsistent records excluded. Results are in `sensitivity_analysis.csv`; the source inconsistencies should remain 
visible when interpreting the main model.

## Limitation

The result is research-support screening, not diagnosis.