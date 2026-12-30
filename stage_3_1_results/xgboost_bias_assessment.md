# XGBoost Bias and Relevance Assessment

## Observed importance

The top SHAP contributions include anger after childbirth, abuse, trust/support, sleep, relationship quality, worry about the newborn and pregnancy length.

## Potential concern

- Several features concern relationship quality, abuse and social support. These may be sensitive and potentially context-dependent.
- The model may learn cultural or socioeconomic patterns that do not generalize beyond the Bangladesh dataset.
- Importance does not prove causation.
- Small subgroup counts are not available in the supplied dataset review, so fairness by demographic subgroup cannot yet be established.

## Recommendation

- Review sensitive-feature use with domain experts.
- Report subgroup performance before clinical or operational use.
- Keep the model research-only and do not make causal claims.
- Do not claim reliable detection of postpartum depression.