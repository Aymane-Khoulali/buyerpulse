
# BuyerPulse — AdaBoost Baseline Experiment

## 1. Objective

Evaluate AdaBoost as a sequential boosting ensemble for
predicting repeat customer purchases within 60 days.

Compare its ranking and threshold-dependent performance
against previously evaluated BuyerPulse models.

## 2. Experimental Protocol

- Training snapshots: 32,873
- Validation snapshots: 9,538
- Primary metric: Average Precision (AP)
- Classification threshold: 0.5
- Historical numerical features: 7
- Random state: 42
- scikit-learn version: 1.9.1

All fitting uses the chronological training partition.

Embargo and held-out test partitions remain excluded
from fitting, validation scoring, and model selection.

## 3. Model Configuration

Algorithm: AdaBoostClassifier

Base estimator: DecisionTreeClassifier

| Parameter | Value |
|---|---|
| n_estimators | 200 |
| learning_rate | 0.1 |
| max_depth | 1 |
| random_state | 42 |
| Fitted weak learners | 200 |

The ensemble uses decision stumps as weak learners.

AdaBoost sequentially adjusts observation weights
according to earlier classification errors.

The experiment uses the supported scikit-learn 1.9.1
AdaBoost implementation without specifying a deprecated
algorithm parameter.

This is an initial configuration, not a tuned model.

## 4. Validation Results

| Metric | AdaBoost |
|---|---:|
| Average Precision | 0.653275 |
| ROC-AUC | 0.792886 |
| Precision | 0.596379 |
| Recall | 0.582320 |
| F1 | 0.589266 |
| True negatives | 5,753 |
| False positives | 1,070 |
| False negatives | 1,134 |
| True positives | 1,581 |

These results use the same 9,538 validation observations
as our previous model experiments.

## 5. Comparison with Random Forest

| Metric | Random Forest | AdaBoost |
|---|---:|---:|
| Average Precision | 0.664222 | 0.653275 |
| ROC-AUC | 0.795183 | 0.792886 |
| Precision | 0.677419 | 0.596379 |
| Recall | 0.487293 | 0.582320 |
| F1 | 0.566838 | 0.589266 |
| False positives | 630 | 1,070 |
| False negatives | 1,392 | 1,134 |

AdaBoost's validation AP is approximately 0.010947
lower than Random Forest's.

At the fixed classification threshold of 0.5,
AdaBoost identifies 258 additional true positives
but also produces 440 additional false positives.

AdaBoost has higher recall and F1, whereas Random
Forest has higher AP, ROC-AUC, and precision.

The differences are descriptive validation results,
not evidence of statistical significance.

## 6. Comparison with Previous Models

| Rank by AP | Model | Validation AP |
|---|---|---:|
| 1 | Random Forest | 0.664222 |
| 2 | AdaBoost | 0.653275 |
| 3 | Bagging | 0.651812 |
| 4 | Logistic Regression | 0.646751 |
| 5 | Tuned KNN | 0.630841 |
| 6 | Tuned Decision Tree | 0.625835 |

AdaBoost exceeds Bagging's AP by approximately
0.001464 and Logistic Regression's AP by approximately
0.006524.

Random Forest remains the provisional leader under
the predefined primary metric.

## 7. Interpretation

AdaBoost demonstrates relatively strong ranking
performance and higher recall at threshold 0.5.

Its higher recall may be useful when identifying
repeat purchasers is more important than avoiding
false-positive predictions.

However, choosing an operational classification
threshold requires explicit business objectives.

Average Precision evaluates ranking across
thresholds and is not equivalent to F1 at 0.5.

No final operational threshold has been selected.

## 8. Automated Verification

Implementation:

- src/adaboost.py
- tests/test_adaboost.py

Verification:

- 21 dedicated AdaBoost tests passed.
- 308 complete BuyerPulse tests passed.
- Weak learner configuration verified.
- Reproducibility verified with synthetic data.
- Probability outputs validated.
- Embargo and test exclusion verified.
- Missing and non-finite features rejected.
- Chronological date overlap rejected.
- Invalid hyperparameters rejected.

## 9. Limitations

- Only one AdaBoost configuration was tested.
- Hyperparameters have not been optimized.
- The validation period covers only April and May 2011.
- No model-specific monthly robustness study was conducted.
- Repeated customer snapshots may be dependent.
- The fixed 0.5 threshold is not necessarily optimal.
- Probability calibration was not evaluated.
- Multiple model comparisons increase selection bias.
- No statistical confidence intervals were calculated.
- No held-out test evaluation was performed.

## 10. Next Steps

1. Commit the AdaBoost implementation and tests.
2. Commit this experiment report.
3. Implement and evaluate XGBoost.
4. Develop leakage-safe chronological stacking.
5. Compare all models under the same validation protocol.
6. Review model complexity and classification tradeoffs.
7. Freeze the final configuration before test evaluation.

AdaBoost is competitive and has the highest observed
recall and F1 among the models evaluated so far.

Random Forest remains the current validation AP leader.

Final model selection remains open.

No customer-level predictions or datasets were exported.
