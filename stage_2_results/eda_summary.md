# Stage 2 EDA Summary

- Dataset: 800 rows and 70 columns.
- Target: `EPDS Result`.
- Target frequencies: {'High': 350, 'Low': 260, 'Medium': 190}.
- Age range: 18-45 years.
- Missing target labels: 0.
- Duplicate rows: 0.
- Duplicate `sr` identifiers: 0.
- EPDS score range: 0-30.
- PHQ-9 score range: 0-27.

## Observations

- The target is a questionnaire-derived screening category, not a diagnosis.
- EPDS and PHQ-9 scores and items must be excluded from a model targeting `EPDS Result` to prevent direct or proxy leakage.
- Maternal/social variables are candidates for modelling, subject to encoding and validation.
- Exact duplicate rows and duplicate identifiers were not found.
- 16 records are inconsistent with the supplied EPDS threshold mapping:
  14 score-9 records labeled Low, one score-8 record labeled Medium, 
and one score-12 record labeled High.
- Missing values exist across many fields and must be analyzed during preprocessing; no values were fabricated.

## Suitability

The Bangladesh dataset is suitable for screening research using `EPDS Result` as the target, but not for clinical diagnosis. It is not yet ready for Stage 3 until all 16 inconsistent label records are resolved or explicitly retained with a documented decision.