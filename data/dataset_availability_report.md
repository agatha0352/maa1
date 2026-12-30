# Stage 1 Dataset Availability Report

Date: 2026-12-30

## Important Stage 1 conclusion

The four supplied files are NHANES laboratory files. They contain laboratory measurements only and no PPD outcome, EPDS, PHQ-9, GAD-7, pregnancy/postpartum status, or participant demographic/psychological variables. They are suitable only for exploratory laboratory feature analysis or for joining to other NHANES files from the same survey cycle and with the same SEQN. They are not labeled PPD training examples.

No reliable three-class PPD model can be trained until a compatible, defensibly labeled PPD dataset is available.

## Cycle caution

The filename suffixes indicate different NHANES cycles. SEQN values are not globally unique across cycles. Do not merge these files without confirming their official survey cycle; only link records within the same cycle.

## Provided files

### B12_D.xpt

- Rows: 9440
- Columns: 3
- Exact columns: SEQN, LBXB12, LBDB12SI
- Duplicate SEQN rows: 0
- Candidate PPD labels: none
- Candidate psychological scores: none

- SEQN: min=31128.0, median=36311.5, max=41474.0, missing=0
- LBXB12: min=50.0, median=542.0, max=70200.0, missing=1391
- LBDB12SI: min=36.9, median=400.0, max=51807.6, missing=1391

### FERTIN_L.xpt

- Rows: 2564
- Columns: 4
- Exact columns: SEQN, WTPH2YR, LBXFER, LBDFERSI
- Duplicate SEQN rows: 0
- Candidate PPD labels: none
- Candidate psychological scores: none

- SEQN: min=130380.0, median=136482.5, max=142307.0, missing=0
- WTPH2YR: min=5.397605346934028e-79, median=32116.487072300166, max=253478.77764529616, missing=0
- LBXFER: min=2.05, median=38.0, max=984.0, missing=614
- LBDFERSI: min=2.05, median=38.0, max=984.0, missing=614

### LAB18T4.xpt

- Rows: 2276
- Columns: 6
- Exact columns: SEQN, WTSTH2YR, WTSTH4YR, LBXT4, LBDT4SI, LBXTSH
- Duplicate SEQN rows: 0
- Candidate PPD labels: none
- Candidate psychological scores: none

- SEQN: min=2.0, median=5001.5, max=9958.0, missing=0
- WTSTH2YR: min=5.397605346934028e-79, median=50334.14397920711, max=935505.326564511, missing=0
- WTSTH4YR: min=5.397605346934028e-79, median=26806.519168839248, max=345844.2865872737, missing=0
- LBXT4: min=0.4, median=7.5, max=18.5, missing=225
- LBDT4SI: min=5.1, median=96.5, max=238.1, missing=225
- LBXTSH: min=0.01, median=1.48, max=81.85, missing=226

### VID_G.xpt

- Rows: 8956
- Columns: 9
- Exact columns: SEQN, LBXVIDMS, LBDVIDLC, LBXVD2MS, LBDVD2LC, LBXVD3MS, LBDVD3LC, LBXVE3MS, LBDVE3LC
- Duplicate SEQN rows: 0
- Candidate PPD labels: none
- Candidate psychological scores: none

- SEQN: min=62161.0, median=67034.5, max=71916.0, missing=0
- LBXVIDMS: min=7.56, median=61.1, max=375.0, missing=1213
- LBDVIDLC: min=5.397605346934028e-79, median=5.397605346934028e-79, max=5.397605346934028e-79, missing=1213
- LBXVD2MS: min=1.45, median=1.45, max=229.0, missing=1208
- LBDVD2LC: min=5.397605346934028e-79, median=1.0, max=1.0, missing=1208
- LBXVD3MS: min=5.21, median=58.05, max=373.67, missing=1213
- LBDVD3LC: min=5.397605346934028e-79, median=5.397605346934028e-79, max=5.397605346934028e-79, missing=1213
- LBXVE3MS: min=1.16, median=3.22, max=31.16, missing=1292
- LBDVE3LC: min=5.397605346934028e-79, median=5.397605346934028e-79, max=1.0, missing=1292

## Laboratory measurement mapping

- B12_D.xpt: LBXB12 = vitamin B12 (pg/mL); LBDB12SI = vitamin B12 (pmol/L).
- FERTIN_L.xpt: LBXFER = ferritin (ng/mL); LBDFERSI = ferritin (ug/L).
- LAB18T4.xpt: LBXT4 = thyroxine/T4 (ug/dL); LBDT4SI = T4 (nmol/L); LBXTSH = thyroid-stimulating hormone (uIU/mL).
- VID_G.xpt: LBXVIDMS = vitamin D 25OHD2+25OHD3 (nmol/L); LBXVD2MS = 25OHD2 (nmol/L); LBXVD3MS = 25OHD3 (nmol/L); LBXVE3MS = epi-25OHD3 (nmol/L).

## Data files still required

### PPD training candidates

- Bangladesh Postpartum Depression Dataset: place original CSV/XLSX files in `data/ppd_bangladesh/`.
- Uganda EPDS Dataset: place original CSV/XLSX files in `data/ppd_uganda/`.
- Postpartum Cortisol Dataset: place original files in `data/postpartum_cortisol/`; verify confirmed PPD labels and participant overlap.

### NHANES support files

- Download demographic, pregnancy, and postpartum/depression questionnaire files for the exact cycle of each laboratory file.
- Join only within one cycle using SEQN, retaining source-cycle metadata.

### Optional clinical source

- MIMIC-IV: place only approved/exported CSV files in `data/mimic_iv/`. Access is controlled and may require PhysioNet credentialing and a data-use agreement.

## Stage 1 result

- Actual NHANES laboratory columns are recorded.
- The NHANES files contain no PPD label or three-class outcome.
- No patient records should be linked across unrelated datasets.
- Missing values must not be fabricated.
- No model training should occur until defensible labeled PPD data is available.

## Supplied PPD/EPDS datasets

### Bangladesh PPD dataset

- File: `PPD_dataset_v3.csv`; rows: 800; columns: 70.
- Exact outcome columns: `PHQ9 Score`, `PHQ9 Result`, `EPDS Score`, `EPDS Result`.
- The file contains postpartum context fields, including `Age of newborn`; there are 800 rows and no duplicate rows.
- EPDS score range: 0-30; no missing EPDS scores.
- Dataset-provided EPDS outcome counts: {'High': 350, 'Low': 260, 'Medium': 190}.
- The supplied EPDS result mapping is predominantly: Low 0-8, Medium 9-12, High 13-30. One score-12 record is labeled High; validate this inconsistency against the source/data dictionary before training.
- PHQ-9 scores and six-level PHQ-9 results are also present.
- No thyroid, cortisol, ferritin, hemoglobin, vitamin B12, or vitamin D laboratory measurements are present.

- Exact columns: sr, Age, Residence, Education Level, Marital status, Occupation before latest pregnancy, Monthly income before latest pregnancy, Occupation After Your Latest Childbirth, Current monthly income, Husband's education level, Husband’s monthly income, Addiction, Total children, Disease before pregnancy, History of pregnancy loss, Family type, Number of household members, Relationship with the in-laws, Relationship with husband, Relationship with the newborn, Relationship between father and newborn, Feeling about motherhood, Recieved Support, Need for Support, Major changes or losses during pregnancy, Abuse, Trust and share feelings, Number of the latest pregnancy, Pregnancy length, Pregnancy plan, Regular checkups, Fear of pregnancy, Diseases during pregnancy, Age of newborn, Age of immediate older children, Mode of delivery, Gender of newborn, Birth compliancy, Breastfeed, Newborn illness, Worry about newborn, Relax/sleep when newborn is tended , Relax/sleep when the newborn is asleep, Angry after latest child birth, Feeling for regular activities, Depression before pregnancy (PHQ2), Depression during pregnancy (PHQ2), Little interest or pleasure in doing things, Feeling down, depressed, or hopeless, Trouble falling or staying asleep, or sleeping too much, Feeling tired or having little energy, Poor appetite or overeating, Feeling bad about yourself or that you are a failure or have let yourself or your family down, rouble concentrating on things, Moving or speaking or restlessness, Thoughts that you would be better off dead, or of hurting yourself, PHQ9 Score, PHQ9 Result, You have been able to laugh and see the funny side of things, You have looked forward with enjoyment to things, You have blamed myself unnecessarily when things went wrong, You have been anxious or worried for no good reason, You have felt scared or panicky for no good reason, Things have been getting to you, You have been so unhappy that you have had difficulty sleeping, You have felt sad or miserable, You have been so unhappy that you have been crying, The thought of harming yourself has occurred , EPDS Score, EPDS Result.

### Uganda EPDS dataset

- File: `records.csv`; rows: 14325; columns: 30.
- Exact EPDS item columns: q1-q10; all 10 items are complete.
- No explicit PPD diagnosis or EPDS outcome column is present.
- Summing q1-q10 yields EPDS totals with range 0-30; no missing totals.
- The file is prenatal (it includes due date and has no postpartum interval or postpartum diagnosis), so it should not be treated as confirmed postpartum depression outcome data.
- No thyroid, cortisol, ferritin, hemoglobin, vitamin B12, or vitamin D laboratory measurements are present.

- Exact columns: Age, homeDistrict, homeCounty, homeSubCounty, homeParish, occupation, workDistrict, workCounty, workSubCounty, workParish, relationshipStatus, spouseOccupation, polygamy, otherChildren, numStillBorn, numMissCarry, education, q1, q2, q3, q4, q5, q6, q7, q8, q9, q10, evaluation_date, dueDate, hospital.

## Stage 1 training suitability

- The Bangladesh dataset is the only supplied dataset containing both EPDS measurements and a dataset-provided three-class EPDS outcome; it is the only immediate candidate for three-class screening model training, subject to data-quality and mapping validation.
- The Uganda dataset provides prenatal EPDS screening features but not a confirmed PPD outcome. It may support EPDS distribution analysis or, only after a documented clinically defensible outcome strategy, compatible outcome modeling.
- NHANES laboratory files have no PPD labels and must not be used as labeled PPD training examples.
- Do not merge Bangladesh and Uganda participants: no shared participant identity or evidence of overlap exists.
