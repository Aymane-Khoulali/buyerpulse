
# BuyerPulse — Phase 9: Finalist Selection Evidence

## 1. Objective

Evaluate the three leading supervised classifiers before
freezing the final model configuration.

Primary selection metric: Average Precision (AP).

Finalists:
- Chronological Stacking
- Random Forest
- XGBoost

## 2. Evaluation Protocol

Training partition: April 2010–January 2011.

Validation partition: April–May 2011.

Validation snapshots: 9,538.

Unique validation customers: 4,822.

Target: Repeat purchase within 60 days.

All three models use the existing frozen baseline
configurations and seven historical purchasing features.

Embargo and held-out test observations were excluded from
model fitting and validation comparisons.

## 3. Overall Validation Performance

| Model | Average Precision |
|---|---:|
| Chronological Stacking | 0.667131 |
| Random Forest | 0.664222 |
| XGBoost | 0.664194 |

Stacking has the highest observed validation AP.

Its absolute improvement over Random Forest is 0.002909.

Its absolute improvement over XGBoost is 0.002937.

These differences are small.

## 4. Monthly Robustness

| Model | April AP | May AP |
|---|---:|---:|
| Chronological Stacking | 0.655628 | 0.679064 |
| Random Forest | 0.652566 | 0.676575 |
| XGBoost | 0.651823 | 0.677534 |

Stacking ranks first in both validation months.

All three models have higher observed AP in May.

This does not establish long-term temporal robustness
because only two validation months were evaluated.

## 5. Customer-Clustered Bootstrap

Bootstrap methodology:

- 1,000 repetitions
- Random seed: 42
- 95% percentile intervals
- Paired model comparisons
- Resampling unit: unique customer
- All snapshots belonging to a sampled customer retained

### Stacking minus Random Forest

Observed AP difference: +0.002909.

95% interval: [+0.000064, +0.005591].

Fraction of bootstrap differences above zero: 0.977.

### Stacking minus XGBoost

Observed AP difference: +0.002937.

95% interval: [-0.001487, +0.007251].

Fraction of bootstrap differences above zero: 0.897.

All 1,000 bootstrap repetitions were valid for each
comparison.

## 6. Interpretation

The Stacking–Random Forest interval lies narrowly
above zero under the customer-clustered bootstrap.

The Stacking–XGBoost interval includes zero.

These intervals describe conditional resampling
uncertainty for the available validation predictions.

They do not correct for repeated model selection on
the same validation window.

They do not demonstrate generalization to unseen
future periods.

## 7. Operational Tradeoffs

At classification threshold 0.5:

| Metric | Stacking | Random Forest |
|---|---:|---:|
| Precision | 0.742424 | 0.677419 |
| Recall | 0.379006 | 0.487293 |
| F1 | 0.501829 | 0.566838 |
| False positives | 357 | 630 |
| False negatives | 1686 | 1392 |

Stacking has higher precision and fewer false positives.

Random Forest has higher recall, higher F1, and fewer
false negatives.

These threshold-based differences must be distinguished
from AP ranking performance.

No decision-threshold optimization was performed.

## 8. Preliminary Model Recommendation

Chronological Stacking is the recommended final candidate
because it leads the overall and both monthly validation
AP comparisons.

However, its advantage is small, and the evidence does
not prove superiority over every alternative.

Random Forest is a simpler alternative with better recall
at the fixed threshold.

Final selection must be formally frozen before accessing
held-out test labels or calculating test performance.

## 9. Limitations

- Repeated use of the same validation period.
- Only two validation months.
- Small AP differences.
- Customer dependence addressed by clustering, but
  future temporal shift remains untested.
- Bootstrap confidence intervals are exploratory.
- No claim of statistically established superiority.
- No final held-out test evaluation performed.

## 10. Verification

The Phase 9 validation analyses completed successfully.

All 522 automated tests passed before the bootstrap
integration tests were added.

After integration, the complete suite reached
531 passing tests.

No embargo or held-out test predictions were generated.

## 11. Next Step

Review and freeze the final model-selection decision,
training configuration, threshold policy, and exact
held-out evaluation procedure before test evaluation.
