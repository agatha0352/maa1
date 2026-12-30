# Stage 3.1 XGBoost Optimization

## Scope

- Existing leakage-safe preprocessing pipeline.
- Same 800 Bangladesh records and `EPDS Result` target.
- 16 inconsistent source labels retained unchanged.
- 80/20 stratified train/test split.
- Five-fold stratified cross-validation.
- No target-derived or EPDS/PHQ-9 leakage columns.

## Hyperparameter search

- 12 parameter candidates sampled.
- Best candidate: {'subsample': 1.0, 'reg_lambda': 1.0, 'reg_alpha': 0.01, 'n_estimators': 80, 'min_child_weight': 1, 'max_depth': 2, 'learning_rate': 0.1, 'gamma': 0.5, 'colsample_bytree': 0.85}
- Best tuning macro recall: 0.5514

## Final test comparison

model,accuracy,precision_macro,recall_macro,f1_macro,roc_auc_ovr_macro,pr_auc_macro,false_negative_rate_macro
original_random_forest,0.55625,0.5132657657657659,0.5124252940042414,0.5122605363984675,0.716361602478945,0.5659374160206134,0.4875747059957586
baseline_xgboost,0.5,0.46053828744299247,0.4598997493734336,0.4573307378676506,0.6972816689217322,0.5419213670366213,
tuned_xgboost,0.56875,0.4987049987049987,0.4948139579718527,0.4636577279785135,0.740195634982089,0.5809235891329515,
class_weighted_xgboost,0.575,0.5294194194194194,0.5300077115866589,0.5293823234999705,0.7301622798531052,0.5640846206652003,


## Selection

- Selected among XGBoost variants: `class_weighted_xgboost`.
- Random Forest remains the retained Stage 3 baseline until a model 
is approved on the same test methodology.
- High-category recall is reported per class in the metrics output.

## Limitations

- Experimental screening support only, not diagnosis.
- Small dataset and source-label inconsistencies.
- SHAP analysis should be reviewed separately for excessive reliance 
on irrelevant or biased features.
- SHAP output is saved in `xgboost_shap_feature_summary.csv` and 
`xgboost_shap_feature_summary.png`.
- No claim of clinical accuracy or guaranteed generalization.