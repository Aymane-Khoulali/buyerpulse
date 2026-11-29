
# BuyerPulse — Decision Tree Baseline

## Experiment Information

- Model: Decision Tree Classifier
- Branch: `feat/ml-baselines`
- Implementation commit: `397dbcb`
- Python: 3.12.15
- scikit-learn: 1.9.1
- Random seed: 42
- Primary metric: Average Precision (AP)
- Classification threshold: 0.5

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

- Classifier: `DecisionTreeClassifier`
- Split criterion: Gini
- Maximum depth: 5
- Minimum samples per leaf: 20
- Random state: 42
- Class weighting: None
- Feature scaling: Not required
- Hyperparameter tuning: None
- Classification threshold: 0.5

The classifier is fitted exclusively on chronological
training observations.

### Learned Tree Structure

- Actual tree depth: 5
- Number of leaves: 32

## Validation Results

| Metric | Result |
|---|---:|
| Samples | 9,538 |
| Positives | 2,715 |
| Negatives | 6,823 |
| Positive prevalence | 0.284651 |
| Random-ranking AP reference | 0.284651 |
| Average Precision | 0.612454 |
| ROC-AUC | 0.759935 |
| Precision | 0.664200 |
| Recall | 0.429834 |
| F1 | 0.521914 |
| True negatives | 6,233 |
| False positives | 590 |
| False negatives | 1,548 |
| True positives | 1,167 |

The tree outperforms the random-ranking AP reference.

Its Average Precision is 0.034297 lower than
Logistic Regression's baseline.

## Baseline Comparison

| Metric | Logistic Regression | Decision Tree | KNN |
|---|---:|---:|---:|
| Average Precision | 0.646751 | 0.612454 | 0.516198 |
| ROC-AUC | 0.795291 | 0.759935 | 0.721897 |
| Precision | 0.630783 | 0.664200 | 0.536444 |
| Recall | 0.522284 | 0.429834 | 0.512339 |
| F1 | 0.571429 | 0.521914 | 0.524115 |

Logistic Regression leads in Average Precision.

Decision Tree has the highest precision at the
fixed classification threshold of 0.5, but lower recall.

## Validation and Testing

- Seventeen dedicated Decision Tree tests passed.
- Complete BuyerPulse test suite: 194 passed.
- Chronological training/validation separation verified.
- Embargo and test observations excluded.
- Invalid hyperparameters and input values rejected.

## Reproduction

From the repository root, activate the virtual
environment and ensure the local training CSV exists.

Run:

`python -c "import pandas as pd; from src.train import train_decision_tree; df = pd.read_csv('data/processed/buyerpulse_training.csv'); print(train_decision_tree(df)[1])"`

Then:

`python -m pytest -q`

## Limitations and Next Steps

- Hyperparameters were fixed, not optimized.
- Tree performance may change with depth and leaf size.
- Tree depth alone does not prove overfitting.
- Customer snapshots are not independent observations.
- Compare all three models using shared validation keys.
- Investigate temporal drift and prediction errors.
- Keep test observations untouched until final evaluation.

No customer identifiers or row-level predictions
are included in this document.
