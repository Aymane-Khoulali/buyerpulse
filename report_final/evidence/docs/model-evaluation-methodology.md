
# BuyerPulse — Model Evaluation & Error Analysis Methodology

## 1. Objective

Phase 6B implements a reusable evaluation framework for
BuyerPulse's 60-day customer repurchase classifiers.

The framework evaluates supplied predictions without
training models or tuning their hyperparameters.

Candidate models developed independently include:

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree

Average Precision (AP) is the primary model-selection metric.

## 2. Evaluation Dataset

The validated BuyerPulse training dataset contains:

- 77,165 customer-snapshot observations
- Seven numerical historical features
- One binary target: `repeat_purchase_60d`
- Chronological partition assignments

Each observation is identified by:

`(Customer ID, ObservationDate)`

The evaluation framework preserves these keys when validating
model comparisons but returns only aggregate metrics.

## 3. Chronological Evaluation Protocol

| Partition | Samples | Purpose |
|---|---:|---|
| Train | 32,873 | Model fitting |
| Embargo | 18,924 | Excluded from modeling |
| Validation | 9,538 | Model comparison and selection |
| Test | 15,830 | Final held-out evaluation |

The evaluation module does not fit models.

The comparison and error-analysis functions accept only
records belonging to the `validation` partition.

The held-out test partition must not be used for model
selection, threshold tuning, or exploratory error analysis.

Embargo snapshots must not enter model evaluation.

## 4. Prediction Inputs

The framework distinguishes three concepts.

### Ground Truth

`y_true`

A one-dimensional sequence of observed binary targets,
where `1` indicates a qualifying repeat purchase.

### Prediction Scores

`y_score`

A one-dimensional sequence of positive-class probabilities
between 0 and 1.

These scores are used for AP, ROC-AUC, and PR curves.

### Binary Predictions

`y_pred`

Derived using a fixed externally supplied threshold:

`y_pred = 1 if y_score >= threshold else 0`

The default threshold is 0.5.

Threshold tuning is outside the responsibility of Phase 6B.

## 5. Average Precision

Average Precision summarizes ranking quality across
precision-recall operating points.

It is calculated using scikit-learn's
`average_precision_score()`.

AP is the project's primary model-selection metric.

Higher AP indicates better ranking of positive customers
relative to negative customers.

AP must be computed from prediction scores rather
than thresholded binary predictions.

### Random-Ranking Reference

For random rankings, the expected AP reference is
approximately the positive-class prevalence.

`random_ap_reference = positives / samples`

The reference varies across chronological partitions.

| Partition | Positive rate | AP reference |
|---|---:|---:|
| Train | 38.48% | 0.3848 |
| Embargo | 26.54% | 0.2654 |
| Validation | 28.47% | 0.2847 |
| Test | 32.49% | 0.3249 |

The primary model-selection reference is the
validation prevalence: approximately 0.2847.

The test and embargo statistics are descriptive
class-balance information only.

## 6. Additional Evaluation Metrics

### ROC-AUC

Measures ranking discrimination between positive
and negative observations.

Requires both target classes.

### Precision

`TP / (TP + FP)`

Measures the proportion of predicted repeat purchasers
who actually repurchase.

### Recall

`TP / (TP + FN)`

Measures the proportion of actual repeat purchasers
identified by the classifier.

### F1 Score

`2 * precision * recall / (precision + recall)`

Balances precision and recall.

### Confusion Matrix

| Actual / Predicted | Negative | Positive |
|---|---:|---:|
| Actual negative | TN | FP |
| Actual positive | FN | TP |

The evaluation framework returns TN, FP, FN, and TP
as separate integer counts.

## 7. Single-Class Edge Cases

ROC-AUC is undefined when the ground-truth target
contains only one class.

The implementation reports `NaN` in this situation.

For the degenerate AP cases, the framework uses
explicit conventions:

- All-negative labels: AP = 0.0.
- All-positive labels: AP = 1.0.

A discriminative PR curve is marked unavailable
when only one class is present.

These conventions avoid unnecessary warnings.

They are not substitutes for evaluating models on
a representative dataset containing both classes.

## 8. Precision-Recall Curves

`precision_recall_curve_data()` produces:

- Precision coordinates
- Recall coordinates
- Decision thresholds
- Average Precision
- Curve availability indicator

The function returns curve data without requiring
plot generation or file writes.

PR curves are intended for comparing positive-class
ranking performance and threshold tradeoffs.

Average Precision is not generally identical to
trapezoidal area under an interpolated PR curve.

## 9. Fair Classifier Comparison

`compare_classifiers()` accepts a shared validation
DataFrame containing the ground-truth labels, snapshot
keys, partition and model probability columns.

Every compared model must provide predictions
for the same customer-snapshot observations.

The framework enforces:

- Validation-only input records.
- Unique customer-snapshot keys.
- Non-missing customer and snapshot keys.
- Binary ground-truth targets.
- Complete prediction scores.
- Valid probability ranges.
- No duplicate model score columns.

Models are ranked primarily by Average Precision
and secondarily by ROC-AUC.

No training, threshold optimization or hyperparameter
selection is performed by this function.

## 10. Class-Balance Analysis

`class_balance_summary()` computes per partition:

- Number of samples
- Positive examples
- Negative examples
- Positive-class prevalence
- Random-ranking AP reference

The function accepts the complete training table
for descriptive partition-level analysis.

It must not be used to select models based on
the test or embargo partitions.

## 11. False-Positive and False-Negative Analysis

`error_analysis_summary()` investigates prediction
errors across three historical features:

- `recency_days`
- `frequency`
- `monetary`

These features describe historical purchasing
behavior available before the observation cutoff.

The function groups records into exploratory
quantile-based intervals.

For each group, it reports:

- Sample count
- Actual positive count
- Actual negative count
- False-positive count
- False-negative count
- False-positive rate
- False-negative rate

### False-Positive Rate

`FP / actual negatives`

### False-Negative Rate

`FN / actual positives`

Rates with zero denominators are reported as `NaN`.

This enables comparisons between groups with
different numbers of observations.

Quantile bins may collapse when many customers
share identical feature values.

Group boundaries are exploratory, not learned
model parameters.

## 12. Privacy and Data Protection

The evaluation framework does not return
individual customer identifiers or raw prediction rows
in its aggregate error-analysis outputs.

Public documentation contains only aggregate statistics.

Generated customer-level datasets remain excluded
from Git.

Model output artifacts must follow the repository's
data-protection conventions.

## 13. Implementation

Source:

`src/evaluate.py`

Public functions:

- `evaluate_binary_classifier()`
- `precision_recall_curve_data()`
- `compare_classifiers()`
- `class_balance_summary()`
- `error_analysis_summary()`

Automated tests:

`tests/test_evaluate.py`

The framework depends on NumPy, pandas and
scikit-learn.

It does not depend on specific trained estimators.

## 14. Testing

Synthetic tests verify:

- Correct AP and ROC-AUC calculations
- Correct confusion-matrix counts
- Precision, recall and F1
- Fixed decision thresholds
- Invalid probability and threshold rejection
- Single-class behavior
- Precision-recall curve consistency
- Partition prevalence
- Validation-only comparisons
- Duplicate-key prevention
- Missing prediction rejection
- Aggregate error reporting
- False-positive and false-negative reconciliation
- Constant-feature handling

Current verification:

- 36 Phase 6B evaluation tests passed.
- 155 total BuyerPulse tests passed.
- No warnings observed.

Run from the repository root:

```bash
python -m pytest tests/ -q
```

## 15. Pending Integration

Aymane's baseline-model workstream will provide
predicted probabilities for the shared validation
customer-snapshot observations.

Integration must verify:

1. Exact alignment of snapshot keys and predictions.
2. Identical validation observations for all models.
3. Appropriate positive-class probability extraction.
4. Consistent metrics and threshold conventions.
5. Evaluation without test-set model selection.

No real trained-model performance results are
reported in Phase 6B.

## 16. Review Status

Status: IMPLEMENTED — awaiting integration review.

Evaluation functions and synthetic tests are implemented.

The framework remains isolated on
`feat/model-evaluation` until reviewed and merged.
