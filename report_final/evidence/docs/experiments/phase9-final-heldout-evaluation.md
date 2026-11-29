
# BuyerPulse — Phase 9 Final Held-Out Evaluation

## 1. Objective

Evaluate the previously selected Chronological Stacking
classifier once on the held-out test partition.

This evaluation follows the model-selection protocol
frozen before test access.

## 2. Reproducibility

Model-selection freeze commit: `591e135`

Final evaluator commit: `30f76c4`

Selected model: Chronological Stacking

Prediction horizon: 60 days

Classification threshold: 0.50

Primary metric: Average Precision

Training procedure: Original chronological training
partition, using the frozen stacking architecture.

No test-based model tuning, feature selection,
threshold adjustment, or model reselection occurred.

## 3. Dataset

Source: UCI Online Retail II, processed through the
BuyerPulse historical feature and labeling pipeline.

Training snapshots: 32,873

Held-out test snapshots: 15,830

Unique test customers: 5,438

Test months:
- August 2011
- September 2011
- October 2011

Positive test snapshots: 5,143

Negative test snapshots: 10,687

Test positive prevalence: 0.324889

## 4. Held-Out Test Results

| Metric | Value |
|---|---:|
| Average Precision | 0.689336 |
| Random-ranking AP reference | 0.324889 |
| ROC-AUC | 0.800397 |
| Precision | 0.778978 |
| Recall | 0.364573 |
| F1 | 0.496689 |
| True negatives | 10,155 |
| False positives | 532 |
| False negatives | 3,268 |
| True positives | 1,875 |

All classification metrics use the frozen threshold
of 0.50.

## 5. Validation Comparison

| Metric | Validation | Held-out test |
|---|---:|---:|
| Average Precision | 0.667131 | 0.689336 |
| ROC-AUC | 0.799138 | 0.800397 |
| Precision | 0.742424 | 0.778978 |
| Recall | 0.379006 | 0.364573 |
| F1 | 0.501829 | 0.496689 |

The observed test AP is 0.022205 higher than
validation AP.

However, test prevalence is higher than validation
prevalence, and AP depends on positive-class prevalence.

The difference does not demonstrate intrinsic model
improvement or statistically established superiority.

ROC-AUC remained approximately stable.

## 6. Operational Interpretation

At threshold 0.50, the classifier produces relatively
high precision but limited recall.

It correctly identifies 1,875 positive test snapshots,
while missing 3,268 positive snapshots.

The model may be useful for prioritizing customers
with relatively high predicted repeat-purchase
likelihood.

Its current threshold is not appropriate for every
business objective, especially those requiring high
recall.

No post-test threshold optimization was performed.

## 7. Scientific Limitations

- Historical dataset from 2009–2011.
- Repeated observations from some customers.
- Validation and test periods have different prevalence.
- Only one final held-out evaluation was conducted.
- No causal interpretation is justified.
- Results do not establish performance on contemporary
  retail data or future business deployments.
- Model selection involved repeated validation
  comparisons before the freeze.

## 8. Integrity and Verification

The frozen model was fitted on 32,873 original
training snapshots.

The held-out evaluation used 15,830 test snapshots.

No validation, embargo, or test observations were
used to fit the final model.

No held-out test predictions were exported.

The full automated test suite passed before
evaluation: 546 tests.

The Git working tree remained clean immediately
after the evaluation.

## 9. Final Conclusion

BuyerPulse's frozen Chronological Stacking classifier
achieved 0.689336 Average Precision and 0.800397
ROC-AUC on the held-out August–October 2011 test set.

This is encouraging evidence of generalization to
a later historical period.

The model provides useful ranking performance,
although its recall at threshold 0.50 remains limited.

The reported configuration is final.

No model changes will be made in response to the
held-out test results.
