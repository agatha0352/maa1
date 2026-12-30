# High-Category Recall Improvement Investigation

## Scope

- Original test set unchanged.
- 16 inconsistent labels retained unchanged.
- Leakage-safe preprocessing.
- Random Forest comparison uses the original Stage 3 test metrics.

## Experiments

accuracy,macro_recall,macro_f1,high_precision,high_recall,high_false_negative_rate,experiment,high_weight_multiplier,threshold,imbalance_method
0.575,0.5300077115866589,0.5293823234999705,0.7027027027027027,0.7428571428571429,0.2571428571428571,high_weight_1.0,1.0,,sample_weight
0.56875,0.5099190283400811,0.5040311653116532,0.5957446808510638,0.8,0.19999999999999996,high_weight_1.5,1.5,,sample_weight
0.5875,0.5121746674378252,0.4923493799433649,0.5849056603773585,0.8857142857142857,0.11428571428571432,high_weight_2.0,2.0,,sample_weight
0.55,0.46734143049932525,0.4355254674403611,0.5338983050847458,0.9,0.09999999999999998,high_weight_3.0,3.0,,sample_weight
0.53125,0.44009061114324277,0.38927603561749907,0.52,0.9285714285714286,0.0714285714285714,high_weight_4.0,4.0,,sample_weight
0.5125,0.4135531135531136,0.3471698113207547,0.4788732394366197,0.9714285714285714,0.02857142857142858,high_threshold_0.15,2.0,0.15,sample_weight_plus_validation_threshold
0.55,0.4949199922884133,0.4865510306686778,0.6265060240963856,0.7428571428571429,0.2571428571428571,smote_training_only,,,SMOTE_training_only


## Threshold method

- Validation-selected High threshold: 0.15.
- Threshold tuning used validation data drawn from the training partition.
- Test labels were not used to select the threshold.

## Confusion-matrix findings

- XGBoost variants can improve Low/Medium behavior but may lose High recall.
- High-category false negatives remain sensitive to class weights and probability thresholds.
- Threshold lowering can increase High recall but may reduce precision and increase false positives.

## Why XGBoost misclassifies High records

- The test confusion matrices show that High examples are not a separable cluster from Low/Medium in the available non-EPDS features.
- The class-weighted and threshold experiments trade false positives for High recall, especially by forcing uncertain records into High.
- The small 800-record dataset and 16 source-label inconsistencies limit stable boundary learning.
- SHAP importance is dominated by social/context variables, which are potentially biased or culturally context-dependent.

## Recommendation

Do not automatically replace Random Forest. Compare the complete table and approve any model change only after reviewing precision-recall trade-offs and clinical research limitations.