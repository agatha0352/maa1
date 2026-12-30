# Data Quality Assessment

- Rows: 800
- Columns: 70
- Exact duplicate rows: 0
- Duplicate `sr` identifiers: 0
- Missing target labels: 0
- Invalid age values outside 18-60: 0
- Invalid-age records: []
- Negative or missing numeric values by column:
  - Age: 0
  - Number of the latest pregnancy: 0

## Leakage assessment

- `EPDS Score` directly determines `EPDS Result`.
- All EPDS item columns are components of `EPDS Score`.
- `PHQ9 Score` and `PHQ9 Result` are additional depression screening variables that may leak the same underlying construct.
- `sr` is an identifier and must not be used as a feature.

## Class imbalance

- Counts: {'High': 350, 'Low': 260, 'Medium': 190}
- Largest/smallest class ratio: 1.842

## Unexpected categorical values

Review categorical values against the supplied data dictionary before encoding. No automatic recoding was performed during Stage 2.

## Modification policy

No rows or values were removed or modified. Stage 2 is exploratory only.