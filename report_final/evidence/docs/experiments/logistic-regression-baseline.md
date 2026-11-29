
# BuyerPulse — Logistic Regression Baseline

## Experiment Information

- Model: Logistic Regression
- Branch: `feat/ml-baselines`
- Implementation commit: `2de74b7`
- Python: 3.12.15
- scikit-learn: 1.9.1
- Random seed: 42
- Primary metric: Average Precision (AP)
- Decision threshold: 0.5

## Dataset

Source: `data/processed/buyerpulse_training.csv`

The dataset contains 77,165 customer-snapshot observations
with seven historical numerical features.

| Partition | Observations | Purpose |
|---|---:|---|
| Train | 32,873 | Model fitting |
| Embargo | 18,924 | Excluded |
| Validation | 9,538 | Model evaluation |
| Test | 15,830 | Held out |

### Features

1. `recency_days`
2. `frequency`
3. `monetary`
4. `average_order_value`
5. `avg_days_between_orders`
6. `purchase_frequency_30d`
7. `unique_products`

Target: `repeat_purchase_60d`

## Model Configuration

- Pipeline: `StandardScaler` → `LogisticRegression`
- Maximum iterations: 2000
- Random state: 42
- Other hyperparameters: scikit-learn defaults
- Probability threshold: 0.5

The scaler and classifier are fitted exclusively on
the chronological training partition.

No hyperparameter tuning or threshold optimization
was performed.

## Validation Results

| Metric | Result |
|---|---:|
| Samples | 9,538 |
| Positives | 2,715 |
| Negatives | 6,823 |
| Positive prevalence | 0.284651 |
| Random-ranking AP reference | 0.284651 |
| Average Precision | 0.646751 |
| ROC-AUC | 0.795291 |
| Precision | 0.630783 |
| Recall | 0.522284 |
| F1 | 0.571429 |
| True negatives | 5,993 |
| False positives | 830 |
| False negatives | 1,297 |
| True positives | 1,418 |

Average Precision is approximately 2.27 times the
validation positive-class prevalence reference.

These are validation results, not final held-out
test results.

## Validation and Testing

- Training-only scaler statistics verified.
- Embargo and test exclusion verified with synthetic data.
- Chronological train/validation separation checked.
- Ten dedicated training tests passed.
- Complete BuyerPulse test suite: 165 passed.

## Reproduction

From the repository root, activate the virtual
environment and ensure the locally generated training
CSV is available.

Run:

`python -m src.train`

Then:

`python -m pytest -q`

## Limitations and Next Steps

- Compare against KNN and Decision Tree.
- Investigate correlated customer-snapshot observations.
- Examine temporal drift and potential overfitting.
- Keep held-out test data untouched until model selection.
- Do not interpret validation performance as final
  generalization performance.

No customer identifiers or row-level predictions
are included in this document.
