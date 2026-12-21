# Verification results

Tests performed in the development environment using Python 3.12, Node 24 and headless Chromium.

| Verification | Result |
|---|---|
| Default training and 5-fold model selection (10 candidates) | PASS |
| Expanded training including XGBoost 3.5.0 and CatBoost 1.2.10 (12 candidates) | PASS |
| 9 API / data / model tests | PASS |
| Real browser workflow incl. prediction, explanations, what-if comparison, model evaluation, subgroup audit, batch validation/drift, history opt-in and deletion, PDF download | PASS |
| Mobile viewport horizontal overflow regression check | PASS |
| React/Tailwind production build | PASS |
| Windows setup script on an actual Windows computer | NOT RUN |
| External validation, production security/accessibility, real-world fairness or regulatory review | NOT RUN |

## Retrospective comparison (same historical 268-row holdout)
| Metric | Original linear regression | Upgraded gradient boosting |
|---|---:|---:|
| MAE (USD) | 2,832.63 | 2,398.86 |
| RMSE (USD) | 4,551.72 | 4,204.48 |
| R² | 0.887252 | 0.903798 |

The upgraded model used 855 fitting records, 214 calibration records and 268 historical test records. Selection used fitting-only cross-validation, with Gradient Boosting mean CV RMSE 4,549.35. XGBoost and CatBoost produced CV RMSE 4,810.51 and 4,651.07 in the extra run; neither improved selection. Nominal 90% split-conformal interval had 92.91% historical-test coverage. These are retrospective metrics, not a guarantee of generalization on future customers.

Default and expanded run reports are included in artifacts. The original notebook's artifacts are preserved and were not deserialized.
