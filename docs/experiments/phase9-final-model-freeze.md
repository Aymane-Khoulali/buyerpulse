
# BuyerPulse — Phase 9 Final Model Freeze

## 1. Purpose

Record the final supervised model selection and evaluation
protocol before accessing the held-out test labels or
calculating held-out test performance.

This document is the pre-test model-selection record.

## 2. Final Selected Model

Model: Chronological Stacking.

Base classifiers:
- Logistic Regression
- Random Forest
- XGBoost

Meta-classifier: Logistic Regression.

Implementation: `src/stacking.py`.

All classifier configurations are those implemented in
the repository at the time of this freeze.

No additional model tuning is authorized after this freeze.

## 3. Selection Rationale

The primary model-selection metric is Average Precision.

Observed validation AP:

| Model | AP |
|---|---:|
| Chronological Stacking | 0.667131 |
| Random Forest | 0.664222 |
| XGBoost | 0.664194 |

Stacking also achieved the highest AP in both April
and May 2011.

Customer-clustered bootstrap comparisons:

- Stacking minus Random Forest:
  observed difference +0.002909;
  95% percentile interval [+0.000064, +0.005591].

- Stacking minus XGBoost:
  observed difference +0.002937;
  95% percentile interval [-0.001487, +0.007251].

These are exploratory, validation-based findings.

The differences are small, and the bootstrap does not
remove selection bias from repeated validation reuse.

Stacking is selected for its consistent observed
performance on the predefined primary metric.

This is not a claim of statistically established
superiority over all alternative classifiers.

## 4. Frozen Features

The feature order is:

1. recency_days
2. frequency
3. monetary
4. average_order_value
5. avg_days_between_orders
6. purchase_frequency_30d
7. unique_products

No additional features or feature-selection procedures
will be introduced for final evaluation.

## 5. Frozen Training Procedure

Use the existing chronological training partition,
covering April 2010 through January 2011.

The final stacking estimator must be built using the
existing `ChronologicalStackingClassifier` and its
current model factories.

Generate meta-training predictions through the existing
forward-chaining, label-maturity-aware procedure.

Fit the meta-model on chronological out-of-fold
predictions.

Refit the base models on the original training partition.

Do not refit on validation, embargo, or held-out test rows.

Do not change hyperparameters, feature transformations,
random seeds, or the stacking architecture.

## 6. Frozen Held-Out Evaluation Procedure

The held-out test partition consists of the existing
August–October 2011 test snapshots.

The final evaluation procedure is:

1. Load the existing processed training dataset.
2. Verify required columns and chronological partitions.
3. Select training rows exclusively for model fitting.
4. Fit the frozen Chronological Stacking model.
5. Generate positive-class scores on held-out test
   observations, without using test labels for fitting.
6. Calculate predefined aggregate test metrics.
7. Record the results without further model selection.

Test observations must never enter fitting,
hyperparameter optimization, calibration, threshold
selection, or feature engineering parameter estimation.

## 7. Frozen Metrics

Primary metric:
- Average Precision (AP)

Secondary metrics:
- ROC-AUC
- Precision
- Recall
- F1 score
- True positives
- True negatives
- False positives
- False negatives

Classification threshold: 0.50.

The threshold will not be optimized on the held-out
test partition.

Report test-set positive prevalence as the random-ranking
AP reference.

Report the number of test snapshots and unique customers.

## 8. Reporting Policy

Conduct one planned held-out test evaluation.

Report the observed results whether they are better
or worse than validation performance.

Do not change the final model based on test outcomes.

Do not repeatedly inspect test performance to select
alternative models or configurations.

Any subsequent experiments must be clearly labeled
post-test exploratory work, not part of the frozen
confirmatory evaluation.

## 9. Statistical Limitations

Customer snapshots are not necessarily independent.

The evaluation covers a limited historical time period.

Repeated validation-based model comparisons can
introduce selection bias.

The bootstrap intervals describe conditional
validation uncertainty, not future generalization.

No claim of causal effects or guaranteed deployment
performance is justified.

## 10. Reproducibility Requirements

Record:

- Git commit containing the freeze
- Python and dependency versions
- Dataset source and partition counts
- Model configuration
- Evaluation command
- Aggregate test results

No customer-level predictions or identifiers should
be committed to the repository.

## 11. Freeze Status

Decision: Chronological Stacking selected.

Primary metric: Average Precision.

Threshold: 0.50.

Training data: original chronological train partition.

Model selection: FROZEN upon committing this document.

Held-out test evaluation: NOT YET PERFORMED.

Any material changes to the selected model or
evaluation procedure after seeing test outcomes
must be disclosed as post-test changes.
