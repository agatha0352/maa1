# Missing Value Assessment

No imputation or record removal was performed.

## Columns with missing values

- `Addiction`: 789 (98.625%).
- `History of pregnancy loss`: 613 (76.625%).
- `Disease before pregnancy`: 588 (73.500%).
- `Current monthly income`: 525 (65.625%).
- `Age of immediate older children`: 517 (64.625%).
- `Monthly income before latest pregnancy`: 437 (54.625%).
- `Diseases during pregnancy`: 371 (46.375%).
- `Feeling for regular activities`: 223 (27.875%).
- `Need for Support`: 167 (20.875%).
- `Abuse`: 38 (4.750%).
- `Husband’s monthly income`: 28 (3.500%).
- `Husband's education level`: 9 (1.125%).
- `Education Level`: 6 (0.750%).
- `Trust and share feelings`: 1 (0.125%).

## Excessive-missingness candidates

- `Addiction`: 98.625% missing.
- `History of pregnancy loss`: 76.625% missing.
- `Disease before pregnancy`: 73.5% missing.
- `Current monthly income`: 65.625% missing.
- `Age of immediate older children`: 64.625% missing.
- `Monthly income before latest pregnancy`: 54.625% missing.
- `Diseases during pregnancy`: 46.375% missing.

These columns should not be automatically excluded; their clinical/survey meaning and modeling prevalence must be assessed in Stage 3. High missingness may make some unsuitable unless retention is justified.

## Target missingness

- `EPDS Result` missing: 0.
