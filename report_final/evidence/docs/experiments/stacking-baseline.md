
# BuyerPulse — Chronological Stacking Baseline Experiment

## 1. Objective

Evaluate a stacking ensemble for predicting customer repeat
purchases within 60 days.

Determine whether combining three strong base classifiers
improves validation Average Precision compared with the
individual models.

This experiment uses chronological out-of-fold predictions
rather than ordinary shuffled or stratified cross-validation.

## 2. Experimental Dataset

Source:
`data/processed/buyerpulse_training.csv`

- Training snapshots: 32,873
- Validation snapshots: 9,538
- Training period: April 2010–January 2011
- Validation period: April–May 2011
- Prediction horizon: 60 days
- Input features: 7 historical purchasing features

The embargo and held-out test partitions were excluded
from all model fitting and validation model selection.

No customer-level predictions or datasets were exported.

## 3. Ensemble Architecture

### Base models

1. Logistic Regression with standardized features
2. Random Forest with bootstrap sampling
3. XGBoost with regularized gradient-boosted trees

Each base model uses its previously evaluated baseline
configuration.

### Meta-model

Logistic Regression with:

- `max_iter=2000`
- `random_state=42`

The meta-model receives three features:

- Logistic Regression positive-class probability
- Random Forest positive-class probability
- XGBoost positive-class probability

It learns a linear combination of these probabilities
through a logistic link function.

## 4. Leakage-Safe Chronological Methodology

Seven forward-chaining folds generate out-of-fold
predictions exclusively within the training partition.

For each prediction cutoff:

1. Select earlier training snapshots.
2. Require each training snapshot's complete 60-day
   target window to have matured by the cutoff.
3. Fit each base classifier on eligible historical data.
4. Predict probabilities for the current cutoff.
5. Append the predictions to the meta-training matrix.

This procedure avoids fitting a base model on the label
of a customer snapshot it subsequently predicts.

No ordinary shuffled K-fold cross-validation is used.

After generating the out-of-fold predictions:

1. Fit the Logistic Regression meta-model.
2. Refit all three base models on the full original
   training partition.
3. Generate base-model probabilities on validation.
4. Use the fitted meta-model to obtain final probabilities.
5. Evaluate with BuyerPulse's existing metrics.

Validation observations are not used to fit either
the base models or the meta-model.

## 5. Verified Chronological Folds

| OOF prediction month | Latest training month | Training rows | OOF rows |
|---|---|---:|---:|
| July 2010 | May 2010 | 4,604 | 2,973 |
| August 2010 | June 2010 | 7,307 | 3,159 |
| September 2010 | July 2010 | 10,280 | 3,321 |
| October 2010 | August 2010 | 13,439 | 3,564 |
| November 2010 | September 2010 | 16,760 | 3,941 |
| December 2010 | October 2010 | 20,324 | 4,266 |
| January 2011 | November 2010 | 24,265 | 4,342 |

Total out-of-fold predictions: **25,566**

Every fold contained both target classes.

The 60-day label-maturity condition was verified
against the chronological observation dates.

## 6. Meta-Model Parameters

| Input | Logistic Regression coefficient |
|---|---:|
| Logistic Regression probability | 1.397028 |
| Random Forest probability | 2.781071 |
| XGBoost probability | 0.019095 |
| Intercept | -2.519383 |

Random Forest received the largest positive coefficient.

XGBoost received a coefficient close to zero, indicating
little additional linear contribution within this fitted
stack compared with the other two probability inputs.

These coefficients are descriptive, not causal.

Correlated model predictions can influence coefficient
magnitude and interpretation.

## 7. Validation Results

| Metric | Chronological Stacking |
|---|---:|
| Average Precision | 0.667131 |
| ROC-AUC | 0.799138 |
| Precision | 0.742424 |
| Recall | 0.379006 |
| F1 | 0.501829 |
| True negatives | 6,466 |
| False positives | 357 |
| False negatives | 1,686 |
| True positives | 1,029 |

Validation samples: **9,538**

Classification threshold: **0.5**

The stacking model achieved the highest observed
validation Average Precision among the evaluated
BuyerPulse configurations.

## 8. Comparison with Random Forest

| Metric | Random Forest | Stacking |
|---|---:|---:|
| Average Precision | 0.664222 | 0.667131 |
| ROC-AUC | 0.795183 | 0.799138 |
| Precision | 0.677419 | 0.742424 |
| Recall | 0.487293 | 0.379006 |
| F1 | 0.566838 | 0.501829 |
| False positives | 630 | 357 |
| False negatives | 1,392 | 1,686 |

Stacking improves validation Average Precision
by approximately 0.002909.

It also improves ROC-AUC and precision.

However, at threshold 0.5, stacking produces:

- 273 fewer false positives
- 294 more false negatives

Stacking therefore favors more selective positive
predictions at this operating threshold.

This tradeoff must be considered in business-oriented
model selection.

## 9. Complete Validation Leaderboard

| Rank | Model | Validation AP |
|---|---|---:|
| 1 | Chronological Stacking | 0.667131 |
| 2 | Random Forest | 0.664222 |
| 3 | XGBoost | 0.664194 |
| 4 | AdaBoost | 0.653275 |
| 5 | Bagging | 0.651812 |
| 6 | Logistic Regression | 0.646751 |
| 7 | Tuned KNN | 0.630841 |
| 8 | Tuned Decision Tree | 0.625835 |

The ranking reflects validation results only.

The held-out test set has not been evaluated.

## 10. Verification and Reproducibility

Implementation:

- `src/stacking.py`
- `tests/test_stacking.py`

Implementation commit: `0ddfaea`

Automated verification:

- 23 dedicated stacking tests passed.
- 359 complete BuyerPulse tests passed.
- Chronological fold boundaries tested.
- Label-maturity conditions tested.
- Embargo/test isolation tested.
- Reproducibility tested.
- Binary probability outputs tested.
- Invalid inputs and dates tested.

The real training run also confirmed seven folds
and 25,566 out-of-fold training predictions.

## 11. Limitations

### Small Average Precision improvement

The observed AP improvement over Random Forest is
approximately 0.002909.

This alone does not establish statistically meaningful
superiority or better generalization.

### Reduced recall at threshold 0.5

Stacking misses more actual repeat purchasers than
Random Forest at the default classification threshold.

Threshold choice should reflect the intended use case.

### Temporal distribution shift

The out-of-fold meta-training probabilities were
generated from models trained on smaller historical
datasets than the final refitted base models.

Their score distributions may differ.

### Repeated customer observations

Customer snapshots are not independent observations.
This should be considered when estimating uncertainty.

### Validation reuse

Multiple models have been compared on the same
validation window, introducing model-selection bias.

### No uncertainty estimates

No customer-clustered confidence intervals or
statistical comparison have yet been produced.

### Held-out test remains untouched

No final generalization claim can be made until
the model selection protocol is frozen and the
held-out test is evaluated.

## 12. Next Steps

1. Commit this experiment report.
2. Review performance and temporal robustness.
3. Evaluate the precision–recall tradeoff.
4. Decide whether threshold optimization is appropriate.
5. Freeze the final model and selection criteria.
6. Perform held-out test evaluation only after freezing.
7. Integrate confirmed results into the final presentation.

## 13. Conclusion

Chronological stacking achieved the highest observed
validation Average Precision of **0.667131**.

Random Forest and XGBoost remain strong alternatives,
especially given the small AP difference and the
different classification tradeoffs.

The stacking experiment completes the planned lineup
of five advanced ensemble approaches.

Final model selection is not yet frozen.

No held-out test evaluation was conducted.
