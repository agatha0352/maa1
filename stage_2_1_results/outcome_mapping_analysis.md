# Outcome Mapping Analysis

## Source documentation

The Bangladesh ZIP contains `PPD_dataset_v3.csv`, `PPD_Data Dictionary_v3.csv`, and no accompanying research paper.

The supplied dictionary defines:

- `EPDS Score`: sum of EPDS items 1-10, each scored 0-3.
- `EPDS Result`: Low (0-8), Medium (9-12), High (13-30).
- The result categories are screening-based analytic categories for ML classification and are not clinical diagnoses.

## Audit result

- Rows in dataset: 800
- Inconsistent mapping rows: 16
- Inconsistent records: [577, 584, 594, 596, 623, 628, 654, 675, 691, 692, 693, 695, 717, 722, 730, 731]

The audit reproduces exactly 16 inconsistent records:

- Record 577: EPDS 9, supplied `Low`, expected `Medium`.
- Record 584: EPDS 9, supplied `Low`, expected `Medium`.
- Record 594: EPDS 9, supplied `Low`, expected `Medium`.
- Record 596: EPDS 9, supplied `Low`, expected `Medium`.
- Record 623: EPDS 9, supplied `Low`, expected `Medium`.
- Record 628: EPDS 9, supplied `Low`, expected `Medium`.
- Record 654: EPDS 9, supplied `Low`, expected `Medium`.
- Record 675: EPDS 9, supplied `Low`, expected `Medium`.
- Record 691: EPDS 9, supplied `Low`, expected `Medium`.
- Record 692: EPDS 9, supplied `Low`, expected `Medium`.
- Record 693: EPDS 9, supplied `Low`, expected `Medium`.
- Record 695: EPDS 9, supplied `Low`, expected `Medium`.
- Record 717: EPDS 9, supplied `Low`, expected `Medium`.
- Record 722: EPDS 9, supplied `Low`, expected `Medium`.
- Record 730: EPDS 8, supplied `Medium`, expected `Low`.
- Record 731: EPDS 12, supplied `High`, expected `Medium`.

## Rule verification

The dictionary, not an external assumption, is the evidence used for expected labels. The 16 records violate that documented rule.

No external research paper or source-author mapping was available in the supplied Bangladesh package, so no alternative threshold convention can be verified.

## Possible causes

- Incorrect category assignment is supported by the 16 boundary violations.
- Data entry errors are possible, particularly 14 score-9 records labeled Low.
- Missing EPDS scores are not the cause; every audited record has a score.
- Different scoring conventions cannot be confirmed because no external paper or alternative source rule is available.
- Unclear documentation is not the primary issue for the rule itself; the dictionary is explicit. The source of the 16 incorrect assignments remains unclear.

No label was modified or corrected.