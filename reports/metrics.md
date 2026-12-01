# Model report

Trained 2026-12-01T17:56:52+00:00 on 8,000 rows, evaluated on 2,000 held-out rows (failure rate 3.40%).

## Model comparison (5-fold CV on the training set)

| Model | Features | PR-AUC | ROC-AUC |
|---|---|---|---|
| random_forest | sensors + engineered | 0.892 ± 0.026 | 0.976 |
| hist_gradient_boosting | sensors + engineered | 0.888 ± 0.017 | 0.975 |
| hist_gradient_boosting | sensors only | 0.793 ± 0.036 | 0.969 |
| random_forest | sensors only | 0.742 ± 0.032 | 0.972 |
| logistic_regression | sensors + engineered | 0.459 ± 0.042 | 0.923 |
| logistic_regression | sensors only | 0.441 ± 0.030 | 0.896 |

**Selected:** random_forest (sensors + engineered)

## Test-set results

- PR-AUC: **0.873** (a random model would score ≈ 0.034)
- ROC-AUC: **0.980**

| Threshold | Precision | Recall | F1 | F2 |
|---|---|---|---|---|
| tuned (0.373) | 0.905 | 0.838 | 0.870 | 0.851 |
| default (0.5) | 0.948 | 0.809 | 0.873 | 0.833 |

Confusion matrix at the tuned threshold: 57 failures caught, 11 missed, 6 false alarms, 1926 correct all-clears.

## Recall by failure mode

| Mode | Test cases | Caught |
|---|---|---|
| TWF – Tool wear failure | 10 | 20% |
| HDF – Heat dissipation failure | 29 | 97% |
| PWF – Power failure | 13 | 100% |
| OSF – Overstrain failure | 16 | 100% |
| RNF – Random failure | 4 | 0% |

Random failures (RNF) are random by design, so no model can predict them.

## Permutation feature importance (drop in PR-AUC)

| Feature | Importance |
|---|---|
| rotational_speed_rpm | 0.393 ± 0.023 |
| temp_diff_k | 0.242 ± 0.027 |
| strain_min_nm | 0.131 ± 0.009 |
| power_w | 0.090 ± 0.010 |
| tool_wear_min | 0.037 ± 0.006 |
| type | 0.033 ± 0.018 |
| torque_nm | 0.026 ± 0.010 |
| air_temperature_k | -0.006 ± 0.009 |
| process_temperature_k | -0.015 ± 0.005 |

Figures: see `reports/figures/`.
