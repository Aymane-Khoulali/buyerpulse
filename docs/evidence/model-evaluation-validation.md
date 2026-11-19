
# BuyerPulse — Model Evaluation Validation Evidence

## 1. Objective

Document the validation evidence for Phase 6B:
Model Evaluation & Error Analysis.

This workstream implements reusable evaluation
functions without training, tuning, or selecting
any classifiers.

## 2. Implementation

Branch: `feat/model-evaluation`

Evaluation module: `src/evaluate.py`

Automated tests: `tests/test_evaluate.py`

Methodology: `docs/model-evaluation-methodology.md`

Primary metric: Average Precision (AP).

## 3. Dataset Reproducibility

The official Phase 5 dataset was regenerated
locally using:

```bash
python scripts/build_training_dataset.py
```

Observed results:

| Metric | Value |
|---|---:|
| Qualifying paid lines | 791,014 |
| Purchase events | 36,939 |
| Customer snapshots | 77,165 |
| Training table columns | 11 |
| Numerical features | 7 |

Output validation: PASSED.

The generated dataset is located under
`data/processed/` and is excluded from Git.

### SHA-256 Reproducibility

Observed checksum:

`c68b73c3c53e8d7e986a5dce9863747e71372acd7d65c6c86ef6d6b96bb9b16a`

The checksum matches the reference recorded in
`docs/training-dataset-pipeline.md`.

Result: PASSED.

## 4. Chronological Class Balance

Aggregate statistics were computed from the
validated Phase 5 training dataset.

| Partition | Samples | Positives | Negatives | Positive rate | Random AP reference |
|---|---:|---:|---:|---:|---:|
| Train | 32,873 | 12,650 | 20,223 | 38.48% | 0.3848 |
| Embargo | 18,924 | 5,023 | 13,901 | 26.54% | 0.2654 |
| Validation | 9,538 | 2,715 | 6,823 | 28.47% | 0.2847 |
| Test | 15,830 | 5,143 | 10,687 | 32.49% | 0.3249 |
| **Total** | **77,165** | **25,531** | **51,634** | **33.09%** | **0.3309** |

### Validation Reference

The primary model-selection partition is
`validation`.

Validation positive prevalence:

`2715 / 9538 = approximately 0.2847`

This prevalence provides the approximate
random-ranking AP reference.

All baseline model comparisons must use the
same 9,538 validation customer-snapshot rows.

The test partition is reserved for final
held-out evaluation.

Embargo snapshots are excluded from modeling.

## 5. Evaluation Function Coverage

The Phase 6B implementation provides:

- `evaluate_binary_classifier()`
- `precision_recall_curve_data()`
- `compare_classifiers()`
- `class_balance_summary()`
- `error_analysis_summary()`

### Metric Coverage

- Average Precision
- ROC-AUC
- Precision
- Recall
- F1
- Confusion-matrix counts
- PR-curve coordinates
- Positive-class prevalence
- Random-ranking AP reference

### Error Analysis Coverage

- False positives and false negatives
- Aggregated analysis by recency
- Aggregated analysis by frequency
- Aggregated analysis by monetary behavior
- Per-group false-positive and false-negative rates
- Privacy-preserving aggregate outputs

## 6. Synthetic Test Evidence

Command:

```bash
python -m pytest tests/test_evaluate.py -q
```

Synthetic tests verify:

- Perfect-classifier metrics
- Known confusion-matrix outcomes
- Average Precision ranking calculation
- Class-prevalence AP reference
- Fixed decision thresholds
- Invalid probability rejection
- Invalid threshold rejection
- Invalid target rejection
- Mismatched prediction lengths
- Single-class ROC-AUC behavior
- Single-class AP conventions
- Single-class PR-curve availability
- PR-curve coordinate consistency
- Chronological class balance
- Validation-only model comparison
- Duplicate snapshot prevention
- Missing prediction rejection
- Aggregate error summaries
- FP/FN count reconciliation
- Constant-feature handling

Observed Phase 6B result:

**36 evaluation tests passed.**

## 7. Complete Project Regression Evidence

Command:

```bash
python -m pytest tests/ -q
```

Observed result:

```text
155 passed in 2.08s
```

No test failures or warnings were reported.

Breakdown:

| Test group | Passing tests |
|---|---:|
| Previously merged BuyerPulse tests | 119 |
| Phase 6B evaluation tests | 36 |
| **Total** | **155** |

Result: PASSED.

## 8. Evaluation Safeguards

### Validation-Only Model Selection

`compare_classifiers()` rejects input containing
train, test, or embargo records.

Only validation observations may be compared
for model selection.

### Snapshot Consistency

Model comparisons use a shared DataFrame containing:

- `Customer ID`
- `ObservationDate`
- `repeat_purchase_60d`
- `partition`
- Model probability-score columns

All compared classifiers are evaluated against
identical customer-snapshot observations.

Duplicate snapshot keys are rejected.

Missing and invalid prediction scores are rejected.

### Probability Validation

The framework requires finite probability values
within the range `[0, 1]`.

### Fixed Threshold

Threshold-dependent metrics use a fixed,
externally selected threshold.

Phase 6B does not optimize thresholds.

### Single-Class Handling

The framework explicitly handles datasets
containing one ground-truth class.

- All-negative AP: 0.0
- All-positive AP: 1.0
- Single-class ROC-AUC: NaN
- Single-class PR curve: unavailable

### Privacy

No individual customer identifiers or
customer-level predictions are included
in the documented evidence.

## 9. Known Limitations

- No trained-model predictions have been
  integrated into this workstream yet.
- Synthetic predictions are used to verify
  evaluation calculations.
- PR-curve plotting and report generation
  remain integration tasks.
- Exploratory quantile bins may collapse
  when feature values contain many ties.
- Repeated customer observations may
  influence statistical uncertainty.
- Threshold choice requires separate
  validation-stage consideration.
- Test-set evaluation is deferred until
  final model selection is complete.

## 10. Integration Contract

Aymane's model-training workstream will supply
positive-class probability scores for the
shared validation customer-snapshot records.

The evaluation framework will:

1. Validate snapshot keys and ground truth.
2. Reject non-validation rows.
3. Confirm complete predictions for each model.
4. Calculate AP and secondary metrics.
5. Rank models by validation AP.
6. Produce aggregate FP/FN analyses.
7. Return summary metrics suitable for
   documentation and comparison.

No model fitting or hyperparameter tuning occurs
inside `src/evaluate.py`.

## 11. Review Status

Status: VALIDATED — pending PR review.

The evaluation framework has passed synthetic
tests and complete project regression testing.

Model-performance results remain pending
integration with trained baseline classifiers.

The branch must not be merged until
joint review is complete.
