# BuyerPulse — Experimental Feature Engineering and Ablation

## 1. Research Objective

Investigate whether additional historical customer-behavior
features provide useful predictive information beyond the seven
features used by the previously frozen BuyerPulse classifiers.

This is a post-selection exploratory experiment.

No changes are made to the original Chronological Stacking
architecture, its frozen threshold, or its previously completed
held-out evaluation.

## 2. Original and Experimental Features

The original seven features are:

1. recency_days
2. frequency
3. monetary
4. average_order_value
5. avg_days_between_orders
6. purchase_frequency_30d
7. unique_products

Three additional exploratory features were engineered:

| Feature | Definition |
|---|---|
| std_days_between_orders | Sample standard deviation of consecutive historical purchase intervals, measured in days |
| monetary_90d | Total qualifying order value during the previous 90 days |
| customer_tenure_days | Days since the earliest observed historical purchase |

For the interval-variability feature, customers with fewer
than two observed inter-order intervals receive a value of zero.

A zero value therefore may represent insufficient interval
history rather than genuinely regular purchasing behavior.

Customer tenure measures the observed duration of history
within the source dataset, not necessarily the customer's
actual lifetime relationship with the retailer.

## 3. Temporal Leakage Prevention

The new features reuse the existing validated purchase-event
construction and cleaning policy.

For every customer snapshot, only events satisfying:

    InvoiceDate < ObservationDate

are eligible.

The 90-day monetary window is:

    [ObservationDate - 90 days, ObservationDate)

Purchases exactly at the observation cutoff are excluded.

All additional features are built separately from the
original production feature module.

The previously frozen seven-feature dataset is not rewritten.

## 4. Dataset Integrity

Original dataset:

- 77,165 customer-month snapshots.
- Seven original historical numerical features.
- 32,873 training snapshots.
- 18,924 embargo snapshots.
- 9,538 validation snapshots.
- 15,830 originally held-out test snapshots.

Experimental development dataset:

- 42,411 customer-month snapshots.
- 32,873 training snapshots.
- 9,538 validation snapshots.
- Ten numerical features.
- No embargo or held-out test rows.

The original customer-snapshot keys, seven feature values,
target labels, and temporal partition assignments were
independently verified against the development subset of
the original dataset.

Original SHA-256:

    c68b73c3c53e8d7e986a5dce9863747e71372acd7d65c6c86ef6d6b96bb9b16a

Experimental SHA-256:

    4d029b0f55da47e58fad5ce6b7274b3f688a571ecd0aa3c6dbb34a6f27d46d81

Both datasets are local, Git-ignored processed artifacts.

## 5. New Feature Distributions

Across the 42,411 development snapshots:

| Feature | Mean | Median | Maximum |
|---|---:|---:|---:|
| std_days_between_orders | 16.435 | 0.000 | 319.604 |
| monetary_90d | 569.864 | 179.060 | 114475.320 |
| customer_tenure_days | 206.200 | 188.478 | 515.677 |

Additional observations:

- 24,325 snapshots have zero interval variability.
- 16,942 snapshots have zero 90-day spending.
- Customer tenure has no zero values.

The high number of zero interval-variability observations
must be interpreted alongside the feature's documented
missing-history convention.

The monetary_90d feature is substantially right-skewed.

## 6. Controlled Model Comparison

Two existing model families were used:

- Logistic Regression with its existing StandardScaler
  pipeline and original hyperparameters.
- Random Forest with its existing baseline hyperparameters.

Models were fitted exclusively on the training partition
and evaluated on the validation partition.

The same chronological snapshots, labels, model
configurations, and random seeds were used.

Only the input feature sets changed.

Primary metric: Average Precision.

Secondary metrics: ROC-AUC, precision, recall, F1,
false negatives, and false positives.

Classification threshold: 0.50, unchanged.

### Seven Features Versus Ten Features

| Model | 7-feature AP | 10-feature AP | AP change |
|---|---:|---:|---:|
| Logistic Regression | 0.646751 | 0.647984 | +0.001233 |
| Random Forest | 0.664522 | 0.666717 | +0.002195 |

Both models show small validation AP increases.

However, these increases are not automatically evidence
of a practically meaningful improvement.

For the ten-feature Random Forest, recall decreased
from 0.478085 to 0.419153 at threshold 0.50.

False negatives increased from 1,417 to 1,577 while
false positives decreased from 615 to 423.

## 7. Individual Feature Ablation

Five configurations were evaluated per model:

1. The original seven features.
2. Original seven plus interval variability.
3. Original seven plus recent 90-day spending.
4. Original seven plus customer tenure.
5. All ten features.

### Validation Average Precision

| Feature configuration | Logistic Regression | Random Forest |
|---|---:|---:|
| Original 7 | 0.646751 | 0.664522 |
| + Interval variability | 0.648588 | 0.670783 |
| + Recent spending | 0.646140 | 0.666561 |
| + Customer tenure | 0.647101 | 0.662790 |
| All 10 | 0.647984 | 0.666717 |

### AP Changes Relative to the Original Seven Features

| Added features | Logistic Regression | Random Forest |
|---|---:|---:|
| Interval variability only | +0.001836 | +0.006261 |
| Recent spending only | -0.000611 | +0.002039 |
| Customer tenure only | +0.000350 | -0.001732 |
| All three | +0.001233 | +0.002195 |

Interval variability provides the largest observed AP
increase for both model families in these ablations.

For Random Forest, this configuration achieved validation
AP 0.670783 compared with 0.664522 for the original
seven-feature version.

At threshold 0.50, that eight-feature Random Forest
produced 1,443 false negatives and 530 false positives,
compared with 1,417 and 615 for the original version.

Thus, the apparent ranking improvement does not eliminate
the underlying precision-recall trade-off.

The complete ten-feature configuration did not produce
the strongest observed Random Forest result.

## 8. Reproducibility

Feature generation:

    python -m scripts.build_experimental_dataset

This creates a new local experimental CSV and refuses
to overwrite an existing output.

Controlled comparison:

    python -m scripts.compare_experimental_features

Individual feature ablation:

    python -m scripts.analyze_experimental_feature_ablation

Each experiment saves aggregate validation results only.
The comparison and ablation scripts refuse to overwrite
previously generated reports.

The experimental dataset must be generated before the
comparison and ablation scripts are run.

## 9. Limitations

1. Multiple feature sets were inspected on the same
   validation partition. The highest validation result
   is subject to selection bias.

2. The observed improvements are small and may not
   generalize to a new evaluation period.

3. These experiments compare particular fixed model
   configurations rather than retuning hyperparameters
   for each feature set.

4. The ablations add each feature individually to the
   seven-feature baseline. They do not isolate every
   possible interaction among the added features.

5. Customer-month observations may repeat customers,
   so they are not independent customer-level samples.

6. The existing random-noise negative-control experiment
   demonstrates that small AP fluctuations require
   cautious interpretation.

7. No confidence interval or independent replication
   establishes a reliable improvement from these features.

8. The experiments do not establish that a higher AP
   is preferable for every business decision threshold.

9. The experimental results cannot justify changing
   the previously frozen model after its final
   held-out evaluation.

10. No held-out test or embargo predictions are generated.

## 10. Conclusion

Three additional leakage-aware historical features
were implemented and evaluated separately from the
original seven-feature BuyerPulse pipeline.

Interval variability was the strongest exploratory
feature under the fixed Logistic Regression and Random
Forest configurations, with a Random Forest validation
AP improvement of approximately 0.0063.

Adding all three features did not consistently outperform
adding only interval variability.

These findings provide useful feature-engineering
evidence for the academic report, but they do not
establish a new independently verified final model.

The original seven-feature Chronological Stacking
selection and its final evaluation remain frozen.
