# Data Leakage Assessment

## Outcome-derived information

- `EPDS Score` directly determines `EPDS Result` and must not be a predictor.
- All EPDS item columns determine `EPDS Score` and must not be predictors.
- `PHQ9 Score` and `PHQ9 Result` are alternative depression-screening scores and may leak the same underlying outcome construct.
- `PHQ9` item responses are also questionnaire-derived depression information and should not be predictors for this target.

## Identifier

- `sr` is an identifier and must be excluded.

## Genuine candidate predictors

Candidate features are non-outcome maternal, social, household, pregnancy, relationship and demographic fields. Their suitability must still be assessed for relevance, missingness and leakage.

No EPDS or PHQ-9-derived field should be included in the model targeting `EPDS Result`.
