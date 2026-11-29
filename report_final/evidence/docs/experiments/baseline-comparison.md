
# BuyerPulse — Baseline Model Comparison

## 1. Objective

Compare three supervised learning classifiers for predicting
whether a customer will make a qualifying repeat purchase
within 60 days of an observation date.

Models:
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree

The primary evaluation metric is Average Precision (AP).

## 2. Reproducibility

- Branch: `feat/ml-baselines`
- Comparison runner commit: `fcc9f9d`
- Python: 3.12.15
- scikit-learn: 1.9.1
- Dataset: `data/processed/buyerpulse_training.csv`
- Evaluation module: `src/evaluate.py`
- Comparison runner: `scripts/compare_baselines.py`

The dataset is generated locally and excluded from Git.

## 3. Dataset and Features

Total: 77,165 customer-snapshot observations.

Features:
1. `recency_days`
2. `frequency`
3. `monetary`
4. `average_order_value`
5. `avg_days_between_orders`
6. `purchase_frequency_30d`
7. `unique_products`

Target: `repeat_purchase_60d`

Each snapshot is identified by:
`(Customer ID, ObservationDate)`.

## 4. Chronological Evaluation Protocol

| Partition | Snapshots | Role |
|---|---:|---|
| Train | 32,873 | Fit models and preprocessing |
| Embargo | 18,924 | Excluded |
| Validation | 9,538 | Compare baselines |
| Test | 15,830 | Reserved for final evaluation |

Only the training partition is used to fit estimators
and learned preprocessing.

All models are compared on exactly the same validation
customer-snapshot observations and ground-truth targets.

The held-out test partition has not been evaluated.

## 5. Model Configurations

### Logistic Regression

- StandardScaler
- LogisticRegression
- max_iter: 2000
- random_state: 42
- Remaining hyperparameters: scikit-learn defaults

### K-Nearest Neighbors

- StandardScaler
- KNeighborsClassifier
- n_neighbors: 5
- weights: uniform
- distance: Euclidean

### Decision Tree

- DecisionTreeClassifier
- criterion: gini
- max_depth: 5
- min_samples_leaf: 20
- random_state: 42
- No feature scaling

All configurations are fixed initial baselines.
No hyperparameter tuning has been conducted.

The decision threshold for reporting binary
classification metrics is 0.5.

## 6. Official Validation Results

| Metric | Logistic Regression | Decision Tree | KNN |
|---|---:|---:|---:|
| Samples | 9,538 | 9,538 | 9,538 |
| Positives | 2,715 | 2,715 | 2,715 |
| Negatives | 6,823 | 6,823 | 6,823 |
| Average Precision | 0.646751 | 0.612454 | 0.516198 |
| ROC-AUC | 0.795291 | 0.759935 | 0.721897 |
| Precision | 0.630783 | 0.664200 | 0.536444 |
| Recall | 0.522284 | 0.429834 | 0.512339 |
| F1 | 0.571429 | 0.521914 | 0.524115 |
| True negatives | 5,993 | 6,233 | 5,621 |
| False positives | 830 | 590 | 1,202 |
| False negatives | 1,297 | 1,548 | 1,324 |
| True positives | 1,418 | 1,167 | 1,391 |

Validation positive prevalence: 0.284651.

Random-ranking AP reference: approximately 0.284651.

## 7. Model Ranking

Ranked by validation Average Precision:

1. Logistic Regression — 0.646751
2. Decision Tree — 0.612454
3. KNN — 0.516198

Logistic Regression leads Decision Tree by 0.034297 AP
and KNN by 0.130553 AP.

All three baselines exceed the validation
random-ranking AP reference.

## 8. Interpretation

Logistic Regression performs best according to the
predefined primary selection metric, Average Precision.

Decision Tree produces fewer false positives and has
the highest precision at the fixed 0.5 threshold,
but achieves lower recall than Logistic Regression.

KNN performs worst among the three initial configurations.

These results support Logistic Regression as the
provisional leading baseline, not as a final model
generalization claim.

## 9. Validation and Quality Assurance

- 202 automated project tests passed.
- All three models use the same seven historical features.
- Shared chronological training/validation protocol.
- Train-only preprocessing is verified.
- Embargo and test observations excluded.
- Validation keys are unique.
- Model predictions are aligned with identical validation
  observations.
- Evaluation performed using Ghizlane's
  `compare_classifiers()` framework.
- No individual customer predictions are exported.

## 10. Reproduction

From the repository root, activate the virtual
environment and ensure the local training CSV exists.

Run:

`python -m scripts.compare_baselines`

Then:

`python -m pytest -q`

The comparison runner trains all three baselines
and prints their aggregate validation metrics.

## 11. Limitations

- Hyperparameters have not been systematically tuned.
- Customer-snapshot observations may be correlated.
- Performance may vary across future observation periods.
- Thresholds have not been optimized.
- Model probability calibration has not been assessed.
- Repeated validation experimentation can introduce
  selection bias.
- The held-out test partition remains unused.

## 12. Next Steps

1. Review the baseline comparison and methodology.
2. Investigate temporal drift and model errors.
3. Consider controlled hyperparameter tuning.
4. Select a final candidate using validation data only.
5. Perform a single final held-out test evaluation
   after model selection is finalized.
6. Document limitations and final findings.

No customer-level records or individual prediction
scores are included in this report.
