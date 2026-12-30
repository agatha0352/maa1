# Stage 4 Dataset Comparison

## Existing Random Forest

- Exact model feature count: 44
- Exact model features:
  - `Age`
  - `Residence`
  - `Education Level`
  - `Marital status`
  - `Occupation before latest pregnancy`
  - `Monthly income before latest pregnancy`
  - `Occupation After Your Latest Childbirth`
  - `Current monthly income`
  - `Husband's education level`
  - `Husband’s monthly income`
  - `Addiction`
  - `Total children`
  - `Disease before pregnancy`
  - `History of pregnancy loss`
  - `Family type`
  - `Number of household members`
  - `Relationship with the in-laws`
  - `Relationship with husband`
  - `Relationship with the newborn`
  - `Relationship between father and newborn`
  - `Feeling about motherhood`
  - `Recieved Support`
  - `Need for Support`
  - `Major changes or losses during pregnancy`
  - `Abuse`
  - `Trust and share feelings`
  - `Number of the latest pregnancy`
  - `Pregnancy length`
  - `Pregnancy plan`
  - `Regular checkups`
  - `Fear of pregnancy`
  - `Diseases during pregnancy`
  - `Age of newborn`
  - `Age of immediate older children`
  - `Mode of delivery`
  - `Gender of newborn`
  - `Birth compliancy`
  - `Breastfeed`
  - `Newborn illness`
  - `Worry about newborn`
  - `Relax/sleep when newborn is tended `
  - `Relax/sleep when the newborn is asleep`
  - `Angry after latest child birth`
  - `Feeling for regular activities`

The existing model uses 44 fields, including maternal age, pregnancy
number, delivery, relationship, family/support and psychosocial fields.
It does not use TSH, TPOAb, ferritin, vitamin D, fetal weight,
hemoglobin or thyroid/cortisol laboratory measurements.

## 2,055-participant clinical dataset

No 2,055-participant clinical dataset file, dictionary or outcome-label
file is present in the project or supplied downloads. The claim that it
contains thyroid, ferritin and obstetric variables cannot be verified
from source data.

Required before a separate clinical model can be developed:

- Original CSV/XLSX/data file.
- Data dictionary with exact column names and units.
- Outcome label file or exact outcome column.
- Participant ID and data provenance.
- Evidence of EPDS screening outcome derivation.
- Confirmation of participant overlap and eligibility.

## Conclusion

Do not add TSH, TPOAb, ferritin or other laboratory fields to the
existing Random Forest interface. They are absent from the model
training features and would be out-of-scope inputs.

A separate clinical-data model should only be proposed after the
2,055-participant source and outcome labels are available. It must not
merge with Bangladesh, Uganda or NHANES records.