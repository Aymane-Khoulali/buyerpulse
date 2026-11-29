# BuyerPulse — Phase 7B: Temporal Robustness & Error Analysis

## 1. Objective

Evaluate the temporal consistency and behavioral error patterns
of the three BuyerPulse baseline classifiers:

- Logistic Regression
- Decision Tree
- K-Nearest Neighbors (KNN)

This analysis complements the model-training and hyperparameter-
tuning workstreams. It does not select hyperparameters, optimize
decision thresholds, or use held-out test data.

## 2. Evaluation Protocol

Dataset: UCI Online Retail II, processed through the validated
BuyerPulse training-dataset pipeline.

Target: Repeat purchase within the next 60 days.

Features: Seven historical customer-behavior features.

Validation period: April and May 2011.

Decision threshold: 0.5.

Primary metric: Average Precision (AP).

The baseline models are fitted using the chronological training
partition only.

Predictions and error analysis are restricted to validation
observations.

Neither embargo nor held-out test observations are predicted
or used for model selection.

### Validation Distribution

| Month | Samples | Positives | Negatives | Prevalence |
|---|---:|---:|---:|---:|
| April 2011 | 4,716 | 1,312 | 3,404 | 27.82% |
| May 2011 | 4,822 | 1,403 | 3,419 | 29.10% |
| Total | 9,538 | 2,715 | 6,823 | 28.47% |

The positive prevalence increases by approximately 1.28
percentage points between April and May.

Because random-ranking AP depends on prevalence, raw AP
differences should be interpreted alongside each month's
positive-class reference rate.

## 3. Monthly Temporal Robustness

### Average Precision

| Model | April AP | May AP | May - April |
|---|---:|---:|---:|
| Logistic Regression | 0.635530 | 0.658085 | +0.022555 |
| Decision Tree | 0.599884 | 0.625862 | +0.025978 |
| KNN | 0.501560 | 0.531134 | +0.029574 |

Logistic Regression achieves the highest AP in both months.

The overall ranking remains unchanged:

1. Logistic Regression
2. Decision Tree
3. KNN

All three models show higher observed AP in May.

However, this does not establish that the models improved
intrinsically, since the monthly evaluation distributions differ.

### AP Above Random-Ranking Reference

| Model | April | May |
|---|---:|---:|
| Logistic Regression | 0.357328 | 0.367127 |
| Decision Tree | 0.321682 | 0.334904 |
| KNN | 0.223358 | 0.240176 |

All models exceed their monthly prevalence references.

Logistic Regression has the largest AP advantage above
the reference in both validation months.

### ROC-AUC

| Model | April | May |
|---|---:|---:|
| Logistic Regression | 0.788560 | 0.802037 |
| Decision Tree | 0.750960 | 0.769202 |
| KNN | 0.718289 | 0.725713 |

Logistic Regression also leads in ROC-AUC during both months.

### Temporal Interpretation

The two-month analysis provides evidence of consistent
baseline ranking across April and May 2011.

It does not prove long-term temporal robustness.

Only two validation months were evaluated, and no formal
uncertainty intervals or significance tests were calculated.

## 4. False-Positive and False-Negative Analysis

At the fixed threshold of 0.5, the combined monthly
classification errors are:

| Model | False positives | False negatives |
|---|---:|---:|
| Logistic Regression | 830 | 1,297 |
| Decision Tree | 590 | 1,548 |
| KNN | 1,202 | 1,324 |

These totals aggregate the April and May confusion counts.

Logistic Regression has the fewest false negatives of the
three models, while Decision Tree has the fewest false positives.

These differences represent different classification tradeoffs.

Threshold-dependent performance should not be confused
with ranking performance measured by AP.

## 5. Behavioral Error Analysis

Error analysis was performed using the existing
`error_analysis_summary()` evaluation function.

Three historical features were investigated:

- `recency_days`
- `frequency`
- `monetary`

Groups were formed using exploratory quantile-based binning.

Because purchasing behavior contains repeated feature values,
some requested quartiles collapse into fewer groups.

Error rates are calculated as:

- False-positive rate = FP / actual negatives
- False-negative rate = FN / actual positives

Both counts and rates are considered to avoid interpreting
large groups as necessarily having worse prediction quality.

### 5.1 Recency

For Logistic Regression, combined validation results show:

| Recency interval, days | False-negative rate |
|---|---:|
| Approximately 0–42 | 23.53% |
| Approximately 42–137 | 51.72% |
| Approximately 137–214 | 91.12% |
| Approximately 214–516 | 99.07% |

The highest-recency group contains 215 actual repeat
purchasers, of whom 213 are classified as negatives.

False-negative rates increase strongly with recency.

Similar directional patterns are observed for Decision Tree
and KNN.

This indicates that all three baselines struggle to identify
some customers who repurchase after long inactivity.

### 5.2 Purchase Frequency

Combined validation results:

| Historical frequency | LR FNR | Tree FNR | KNN FNR |
|---|---:|---:|---:|
| 1–3 purchases | 99.31% | 100.00% | 83.45% |
| 4–5 purchases | 75.93% | 75.46% | 66.44% |
| 6 or more purchases | 7.82% | 25.23% | 22.27% |

For Logistic Regression, the lowest-frequency group
contains 864 actual positive cases, with 858 missed.

In contrast, the highest-frequency group has a much
lower false-negative rate.

However, Logistic Regression also has a 74.81%
false-positive rate in the highest-frequency group.

The model's threshold-based decisions differ substantially
across frequency groups.

### 5.3 Monetary Value

For Logistic Regression, combined validation results:

| Historical monetary interval | FNR | FPR |
|---|---:|---:|
| Approximately 3–310 | 99.20% | 0.05% |
| Approximately 310–731 | 96.45% | 0.95% |
| Approximately 731–1,879 | 71.10% | 13.35% |
| Above approximately 1,879 | 12.30% | 57.51% |

Low-spending groups have exceptionally high false-negative
rates at threshold 0.5.

High-spending groups have lower false-negative rates but
substantially higher false-positive rates.

The same broad pattern appears in the other baseline models.

### Behavioral Interpretation

At the current fixed threshold, the classifiers tend to
assign positive predictions more readily to customers with
recent, frequent, and higher-value purchase histories.

Customers with sparse or older purchase histories are more
frequently classified as negative.

These are descriptive associations, not causal findings.

Recency, frequency, and monetary value are interrelated.

The analysis does not isolate the independent causal
effect of any single feature.

## 6. Monthly Behavioral Consistency

The broad behavioral error patterns occur in both April
and May 2011.

For Logistic Regression:

| Customer group | April FNR | May FNR |
|---|---:|---:|
| Lowest-frequency group | 99.68% | 99.55% |
| Highest-frequency group | 8.06% | 7.60% |
| Lowest-monetary group | 99.23% | 99.15% |
| Highest-monetary group | 13.55% | 11.22% |

Important limitation:

Quantile boundaries were calculated separately for each
period, so these rows represent corresponding relative
groups rather than exactly identical numerical intervals.

The combined validation visualizations use shared groups
across all three models.

## 7. Visual Evidence

All figures are generated reproducibly from aggregate
validation results.

### Monthly Average Precision

![Monthly Average Precision](../figures/phase7b/monthly_average_precision.png)

Shows monthly AP for all three baseline models, alongside
the corresponding random-ranking AP references.

### Recency Error Rates

![Recency Error Rates](../figures/phase7b/recency_days_error_rates.png)

Shows FNR and FPR across customer-recency groups.

### Purchase Frequency Error Rates

![Frequency Error Rates](../figures/phase7b/frequency_error_rates.png)

Shows classification error rates across historical
purchase-frequency groups.

### Monetary Error Rates

![Monetary Error Rates](../figures/phase7b/monetary_error_rates.png)

Shows error patterns across historical monetary groups.

Figure labels are rounded for readability.

Underlying statistical calculations use the original
feature values and quantile boundaries.

## 8. Reproducibility

Run commands from the BuyerPulse repository root with
the required Python environment activated.

### Monthly Metrics

```bash
python -m scripts.analyze_temporal_robustness
```

### Behavioral Errors

```bash
python -m scripts.analyze_behavioral_errors
```

### Regenerate Figures

```bash
python -m scripts.visualize_phase7b
python -m scripts.visualize_behavioral_errors
```

### Run Automated Tests

```bash
python -m pytest tests/ -q
```

Observed complete test result:

**237 passed in 3.67 seconds.**

The 35 new Phase 7B tests cover:

- Validation-month checks
- Chronological partition isolation
- Prediction-count reconciliation
- Missing or malformed data
- Binary-target validation
- Aggregate-only behavioral outputs
- FP/FN reconciliation
- Visualization creation
- Interval formatting
- Invalid chart inputs

No customer-level predictions are written by the
analysis scripts.

## 9. Limitations

1. Temporal evaluation covers only April and May 2011.
2. No statistical confidence intervals were computed.
3. The decision threshold remains fixed at 0.5.
4. Threshold-dependent group error rates do not measure
   ranking quality within each behavioral group.
5. Exploratory quantile intervals may collapse because
   of repeated feature values.
6. Monthly bin boundaries differ.
7. Repeated observations from the same customer mean
   snapshots are not necessarily independent.
8. Behavioral associations do not establish causation.
9. No held-out test evaluation was conducted.

## 10. Recommendations for the Model-Selection Workstream

The following findings should be shared with Aymane:

- Logistic Regression leads in both validation months.
- Its ranking advantage is consistent across April and May.
- Sparse-history customers show very high false-negative rates
  at threshold 0.5.
- High-frequency and high-spending customer groups often
  show substantially higher false-positive rates.
- Model selection should distinguish AP from threshold-based
  operational performance.
- Any subsequent threshold choice should be based on
  validation data without consulting held-out test results.

These are findings for consideration, not instructions to
modify the training pipeline or independently tune models.

## 11. Conclusion

BuyerPulse's Logistic Regression baseline demonstrates
the strongest observed ranking performance in both
validation months.

Nevertheless, behavioral error analysis reveals large
differences in threshold-based classification outcomes
between customer groups.

The project should report both overall model performance
and these group-level limitations.

Phase 7B provides reproducible aggregate evidence to
support later model-selection discussions without
compromising the held-out test partition.
