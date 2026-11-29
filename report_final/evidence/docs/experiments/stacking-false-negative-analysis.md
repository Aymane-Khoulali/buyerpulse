# BuyerPulse — Chronological Stacking False-Negative Analysis

## 1. Objective

Investigate the false negatives produced by the previously
selected Chronological Stacking classifier at its frozen
classification threshold of 0.50.

The analysis addresses three questions:

1. Where do missed repeat-purchase observations fall within
   the model's predicted probability distribution?
2. How do missed repeat purchasers differ from correctly
   detected repeat purchasers?
3. How do hypothetical classification thresholds affect
   precision, recall, false positives, and false negatives?

This is a post-selection, exploratory validation analysis.
It does not modify the frozen final model or its threshold.

## 2. Reproducibility and Data Isolation

The original Chronological Stacking classifier is reconstructed
using the existing model factories and the original training
partition only.

- Training snapshots: 32,873.
- Validation snapshots: 9,538.
- Prediction horizon: 60 days.
- Original features: seven historical customer-behavior features.
- Frozen classification threshold: 0.50.
- Expected validation Average Precision: 0.6671309467.

The reconstructed model reproduced the documented Average
Precision and original validation confusion matrix.

Run the analysis using:

    python -m scripts.analyze_stacking_false_negatives

Generate the report figures using:

    python -m scripts.visualize_stacking_false_negatives

Only aggregate validation results are exported.
No customer-level predictions or held-out test evaluations
are produced.

## 3. Frozen Validation Performance

| Metric | Value |
|---|---:|
| Validation snapshots | 9,538 |
| Actual positives | 2,715 |
| Actual negatives | 6,823 |
| Average Precision | 0.667131 |
| ROC-AUC | 0.799138 |
| Precision | 0.742424 |
| Recall | 0.379006 |
| F1 | 0.501829 |
| True negatives | 6,466 |
| False positives | 357 |
| False negatives | 1,686 |
| True positives | 1,029 |

At threshold 0.50, the model correctly identifies 1,029
of the 2,715 actual repeat-purchase snapshots while
missing 1,686.

Consequently, the classifier favors relatively high
precision but has limited recall at the frozen threshold.

## 4. Predicted Scores of Missed Repeat Purchasers

| Predicted probability band | False negatives |
|---|---:|
| [0.0, 0.1) | 4 |
| [0.1, 0.2) | 421 |
| [0.2, 0.3) | 523 |
| [0.3, 0.4) | 390 |
| [0.4, 0.5) | 348 |
| Total | 1,686 |

Among the 1,686 missed positive snapshots:

- 948, or approximately 56.2%, received scores below 0.30.
- 348, or approximately 20.6%, received scores between
  0.40 and 0.50.
- Only four received scores below 0.10.

Therefore, the false-negative problem is not limited
to borderline predictions immediately below 0.50.

Many actual repeat purchasers received materially
lower predicted probabilities.

## 5. Behavioral Profiles

The following table compares historical feature medians
among actual positives, grouped by prediction outcome.

| Feature | False negative | True positive |
|---|---:|---:|
| Recency (days) | 101.580 | 19.459 |
| Purchase frequency | 3 | 13 |
| Monetary value | 981.625 | 4,833.740 |
| Average order value | 310.745 | 354.281 |
| Average days between orders | 55.951 | 30.008 |
| Purchases in last 30 days | 0 | 1 |
| Unique products | 47 | 148 |

Missed repeat purchasers tend to have:

- Longer inactivity since their previous purchase.
- Fewer historical orders.
- Lower total historical spending.
- Longer intervals between orders.
- Less recent purchasing activity.
- Fewer unique products purchased.

These differences are consistent with the model
assigning lower scores to customers with weaker
historical evidence of repeat purchasing.

This is a descriptive association, not proof that
a particular feature caused an individual prediction.

## 6. Relationship to Permutation Importance

The separate validation permutation-importance
experiment ranked purchase frequency and recency
as the two most influential features under the
mean Average Precision decrease criterion.

The false-negative profiles are consistent with
that finding:

- Missed purchasers have much lower median
  purchase frequency.
- Missed purchasers have much higher median recency.

However, permutation importance does not establish
causal effects. Correlated features may share
predictive information.

## 7. Exploratory Threshold Sensitivity

| Threshold | Precision | Recall | FN | FP |
|---|---:|---:|---:|---:|
| 0.30 | 0.5698 | 0.6508 | 948 | 1,334 |
| 0.40 | 0.6639 | 0.5072 | 1,338 | 697 |
| 0.50 (frozen) | 0.7424 | 0.3790 | 1,686 | 357 |
| 0.60 | 0.8229 | 0.2755 | 1,967 | 161 |

Reducing the threshold from 0.50 to 0.30 would,
on this validation partition:

- Reduce false negatives from 1,686 to 948.
- Identify 738 additional actual positive snapshots.
- Increase false positives from 357 to 1,334.
- Raise recall from approximately 37.9% to 65.1%.
- Reduce precision from approximately 74.2% to 57.0%.

These values illustrate the trade-off between
identifying more repeat purchasers and generating
additional false-positive predictions.

All alternatives are exploratory validation scenarios.
They are not new final threshold selections.

The original frozen threshold remains 0.50.

## 8. Interpretation

The model has relatively strong ranking performance
according to validation Average Precision, yet its
binary decisions exhibit limited recall at 0.50.

These results are not contradictory:

Average Precision evaluates the ranking of predicted
scores over a range of decision thresholds, whereas
precision, recall, and F1 at 0.50 describe the binary
decisions produced by that specific threshold.

The analysis suggests that historically infrequent
or inactive customers who subsequently return are
particularly challenging for the classifier.

## 9. Limitations

1. The analysis uses customer-month snapshots, not
   necessarily unique customers. A customer can
   contribute observations in multiple months.
2. Historical group differences are descriptive and
   do not establish causality.
3. Threshold scenarios use the existing validation
   partition and are not independently validated
   operational policies.
4. The costs of false positives and false negatives
   have not been specified by a business stakeholder.
5. The model's predicted scores are used as ranking
   scores; this analysis does not establish that
   probabilities are perfectly calibrated.
6. Findings do not justify changing the original
   frozen model after its held-out evaluation.
7. No new model or feature is selected using the
   previously reported held-out test results.

## 10. Generated Artifacts

Machine-readable tables:

- reports/tables/stacking_validation_score_distribution.csv
- reports/tables/stacking_false_negative_profiles.csv
- reports/tables/stacking_validation_threshold_scenarios.csv

Report figures:

- reports/figures/eda/stacking_false_negative_score_bands.png
- reports/figures/eda/stacking_false_negative_profiles.png
- reports/figures/eda/stacking_threshold_sensitivity.png

## 11. Conclusion

Chronological Stacking missed 1,686 of 2,715 actual
repeat-purchase validation snapshots at its frozen
0.50 threshold.

Missed repeat purchasers generally had weaker
historical purchasing activity and longer inactivity
periods than correctly identified purchasers.

Hypothetical lower thresholds substantially improve
recall but also increase false positives.

The findings help explain the model's operational
limitations without changing its frozen architecture,
model selection, threshold, or final held-out results.
