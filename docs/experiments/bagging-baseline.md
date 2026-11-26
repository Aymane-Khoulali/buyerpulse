
# BuyerPulse — Bagging Classifier Baseline Experiment

## 1. Objective

Evaluate bootstrap aggregation of Decision Trees for
predicting customer repeat purchases within 60 days.

Compare Bagging against Random Forest and Logistic Regression
using the existing chronological validation protocol.

## 2. Experimental Protocol

- Training observations: 32,873
- Validation observations: 9,538
- Primary metric: Average Precision (AP)
- Classification threshold: 0.5
- Historical numerical features: 7
- Random state: 42

All model fitting uses the chronological training partition.

The embargo and held-out test partitions are excluded from
fitting, validation scoring, and model selection.

## 3. Model Configuration

Algorithm: sklearn.ensemble.BaggingClassifier

Base estimator: DecisionTreeClassifier

| Parameter | Value |
|---|---|
| n_estimators | 200 |
| max_depth | 8 |
| min_samples_leaf | 20 |
| criterion | gini |
| max_samples | 1.0 |
| max_features | 1.0 |
| bootstrap | True |
| bootstrap_features | False |
| random_state | 42 |
| n_jobs | -1 |

Each estimator receives a bootstrap sample drawn from
the training observations.

All seven features are available to each base tree.
There is no additional random feature subset selection.

No feature scaling is required.

This is an initial configuration, not a tuned model.

## 4. Validation Results

| Metric | Bagging |
|---|---:|
| Average Precision | 0.651812 |
| ROC-AUC | 0.781328 |
| Precision | 0.680066 |
| Recall | 0.454880 |
| F1 | 0.545134 |
| True negatives | 6,242 |
| False positives | 581 |
| False negatives | 1,480 |
| True positives | 1,235 |

All results are calculated on the same 9,538 validation
observations used for the previous model experiments.

## 5. Comparison with Random Forest

| Metric | Random Forest | Bagging |
|---|---:|---:|
| Average Precision | 0.664222 | 0.651812 |
| ROC-AUC | 0.795183 | 0.781328 |
| Precision | 0.677419 | 0.680066 |
| Recall | 0.487293 | 0.454880 |
| F1 | 0.566838 | 0.545134 |
| False positives | 630 | 581 |
| False negatives | 1,392 | 1,480 |

Bagging's validation AP is approximately 0.012410
lower than Random Forest's.

Bagging produces 49 fewer false positives, but also
88 additional false negatives at the fixed 0.5 threshold.

Random Forest retains the stronger AP, ROC-AUC,
recall, and F1.

The comparison is descriptive and does not establish
a statistically significant difference.

## 6. Comparison with Logistic Regression

| Model | Validation AP |
|---|---:|
| Random Forest | 0.664222 |
| Bagging | 0.651812 |
| Logistic Regression | 0.646751 |

Bagging exceeds the Logistic Regression baseline AP
by approximately 0.005061.

The improvement is observed only on validation data.

## 7. Bootstrap Verification

Automated synthetic-data tests verified:

- The ensemble uses bootstrap sampling.
- Each estimator receives resampled training observations.
- Repeated observation indices occur within bootstrap samples.
- All seven input features are provided to each estimator.
- Fixed random seeds produce reproducible predictions.
- Embargo and test observations do not affect model results.
- Invalid configurations and missing features are rejected.
- Non-finite features and overlapping dates are rejected.

Test results:

- 19 dedicated Bagging tests passed.
- 287 complete BuyerPulse tests passed.

## 8. Reproducibility

Implementation files:

- src/bagging.py
- tests/test_bagging.py

The model uses the shared chronological training and
evaluation workflow in src/train.py.

The experiment used the locally generated BuyerPulse
training dataset, which is excluded from Git.

No customer-level predictions were exported.

## 9. Current Leaderboard

| Rank | Model | Validation AP |
|---|---|---:|
| 1 | Random Forest | 0.664222 |
| 2 | Bagging | 0.651812 |
| 3 | Logistic Regression | 0.646751 |
| 4 | Tuned KNN | 0.630841 |
| 5 | Tuned Decision Tree | 0.625835 |

Random Forest remains the provisional validation AP leader.

## 10. Limitations

- Only one Bagging configuration was evaluated.
- No Bagging hyperparameter tuning has been performed.
- Random Forest and Bagging use different split-level
  feature-selection mechanisms.
- The comparison does not isolate feature randomization
  as the sole cause of performance differences.
- Multiple validation experiments may create selection bias.
- Repeated customer snapshots are not fully independent.
- No uncertainty intervals were calculated.
- No held-out test evaluation was conducted.

## 11. Next Steps

1. Commit the Bagging implementation and tests.
2. Commit this experiment report.
3. Implement and evaluate AdaBoost.
4. Implement and evaluate XGBoost.
5. Investigate leakage-safe chronological stacking.
6. Compare the candidate models before final selection.
7. Reserve the held-out test set for the final evaluation.

Bagging is competitive but does not outperform Random
Forest on the primary validation metric.

Final model selection remains open.
