
# BuyerPulse — Controlled Hyperparameter Tuning

## 1. Objective

Evaluate a limited, predefined hyperparameter search for
three repeat-purchase prediction models:

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree

The primary selection metric is Average Precision (AP)
on the chronological validation partition.

## 2. Reproducibility

- Branch: `feat/model-tuning`
- Tuning implementation commit: `863fae1`
- Tuning runner commit: `f32b568`
- Python: 3.12.15
- scikit-learn: 1.9.1
- Dataset: `data/processed/buyerpulse_training.csv`
- Tuning engine: `src/tuning.py`
- Runner: `scripts/run_tuning.py`

The customer-level dataset is generated locally and
excluded from version control.

## 3. Chronological Evaluation Protocol

| Partition | Observations | Usage |
|---|---:|---|
| Train | 32,873 | Fit models and preprocessing |
| Embargo | 18,924 | Excluded |
| Validation | 9,538 | Hyperparameter comparison |
| Test | 15,830 | Reserved for final evaluation |

All configurations use the same seven historical numerical
features and identical validation observations.

Preprocessing is fitted exclusively on training observations.

No test-set evaluation or optimization was performed.

## 4. Fixed Search Space

### Logistic Regression

Regularization strength:

- C = 0.1
- C = 1.0
- C = 10.0

All other parameters are inherited from the baseline,
including StandardScaler and max_iter=2000.

### K-Nearest Neighbors

- n_neighbors: 5, 15, 31
- weights: uniform, distance
- Distance metric: Euclidean
- Preprocessing: StandardScaler

Total: 6 configurations.

### Decision Tree

- max_depth: 3, 5, 7
- min_samples_leaf: 20, 50
- criterion: gini
- random_state: 42

Total: 6 configurations.

Overall search: 15 configurations.

## 5. Complete Validation Results

| Model | Configuration | AP | ROC-AUC | F1 |
|---|---|---:|---:|---:|
| Logistic Regression | C=10 | 0.646762 | 0.795292 | 0.571429 |
| Logistic Regression | C=1 | 0.646751 | 0.795291 | 0.571429 |
| Logistic Regression | C=0.1 | 0.646671 | 0.795273 | 0.570680 |
| KNN | k=31, distance | 0.630841 | 0.778841 | 0.563976 |
| Decision Tree | depth=7, leaf=50 | 0.625835 | 0.770011 | 0.527182 |
| KNN | k=31, uniform | 0.621636 | 0.781082 | 0.563944 |
| Decision Tree | depth=5, leaf=50 | 0.613763 | 0.765211 | 0.508382 |
| Decision Tree | depth=5, leaf=20 | 0.612454 | 0.759935 | 0.521914 |
| KNN | k=15, distance | 0.610985 | 0.762651 | 0.548284 |
| Decision Tree | depth=7, leaf=20 | 0.605239 | 0.744542 | 0.525336 |
| KNN | k=15, uniform | 0.592812 | 0.764631 | 0.553766 |
| Decision Tree | depth=3, leaf=20 | 0.561453 | 0.762397 | 0.483660 |
| Decision Tree | depth=3, leaf=50 | 0.561453 | 0.762397 | 0.483660 |
| KNN | k=5, distance | 0.549891 | 0.721685 | 0.522015 |
| KNN | k=5, uniform | 0.516198 | 0.721897 | 0.524115 |

## 6. Best Tuned Candidate Per Model

| Model | Configuration | Validation AP |
|---|---|---:|
| Logistic Regression | C=10 | 0.646762 |
| KNN | k=31, distance | 0.630841 |
| Decision Tree | depth=7, leaf=50 | 0.625835 |

The highest observed validation AP is 0.646762,
achieved by Logistic Regression with C=10.

## 7. Comparison Against Baselines

| Model | Baseline AP | Best tuned AP | Difference |
|---|---:|---:|---:|
| Logistic Regression | 0.646751 | 0.646762 | +0.000011 |
| KNN | 0.516198 | 0.630841 | +0.114643 |
| Decision Tree | 0.612454 | 0.625835 | +0.013381 |

KNN shows the largest improvement within the
predefined search space.

The Logistic Regression improvement is extremely small.

All comparisons are based exclusively on validation data.

## 8. Provisional Model-Selection Decision

The preferred provisional configuration is:

**Logistic Regression with C=1.0.**

Rationale:

- It is the original, established baseline configuration.
- Its validation AP is 0.646751.
- C=10 achieves only 0.000011 higher AP.
- Both configurations produce the same reported F1.
- The slight improvement is not sufficient evidence
  of a meaningful generalization advantage.
- Retaining C=1 avoids changing the model based on
  a negligible difference in one validation period.

This is a provisional decision pending robustness review.

## 9. Quality Assurance

- 9 dedicated tuning-engine tests passed.
- 4 dedicated tuning-runner tests passed.
- Complete BuyerPulse test suite: 215 passed.
- Candidate grid verified before the real experiment.
- Training/validation chronology enforced.
- Embargo/test exclusion tested.
- Reproducibility tested using synthetic data.
- Results independently reproduced using the CLI.
- No customer-level predictions were exported.

## 10. Reproduction

From the repository root, activate the virtual
environment and ensure the training CSV is available.

Run:

`python -m scripts.run_tuning`

Then:

`python -m pytest -q`

Both commands require the pinned project dependencies.

## 11. Limitations

- Hyperparameter selection uses one validation period.
- Repeated model comparisons can introduce selection bias.
- Customer snapshots are not independent observations.
- Temporal robustness has not yet been reviewed.
- Probability calibration was not evaluated.
- The search space is intentionally limited.
- No held-out test evaluation has been performed.

## 12. Next Steps

1. Review temporal robustness findings from Phase 7B.
2. Confirm or revise the provisional model choice
   using validation-only evidence.
3. Freeze the final configuration before testing.
4. Evaluate on the held-out test set only after
   model selection is complete.
5. Document final metrics and limitations.

No individual customer records or prediction scores
are included in this report.
