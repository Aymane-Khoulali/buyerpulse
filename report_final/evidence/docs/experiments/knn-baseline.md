
# BuyerPulse — K-Nearest Neighbors Baseline

## Experiment Information

- Model: K-Nearest Neighbors (KNN)
- Branch: `feat/ml-baselines`
- Implementation commit: `2a9f5e9`
- Python: 3.12.15
- scikit-learn: 1.9.1
- Primary metric: Average Precision (AP)
- Classification threshold: 0.5

## Dataset

Source: `data/processed/buyerpulse_training.csv`

The dataset contains 77,165 customer-snapshot observations
with seven historical numerical features.

| Partition | Observations | Purpose |
|---|---:|---|
| Train | 32,873 | Fit preprocessing and model |
| Embargo | 18,924 | Excluded |
| Validation | 9,538 | Evaluate baseline |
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

- Pipeline: `StandardScaler` → `KNeighborsClassifier`
- Neighbors: 5
- Neighbor weighting: uniform
- Distance metric: Minkowski, p=2 (Euclidean)
- Classification threshold: 0.5
- Hyperparameter tuning: none

The scaler and KNN classifier are fitted exclusively
on the chronological training partition.

## Validation Results

| Metric | Result |
|---|---:|
| Samples | 9,538 |
| Positives | 2,715 |
| Negatives | 6,823 |
| Positive prevalence | 0.284651 |
| Random-ranking AP reference | 0.284651 |
| Average Precision | 0.516198 |
| ROC-AUC | 0.721897 |
| Precision | 0.536444 |
| Recall | 0.512339 |
| F1 | 0.524115 |
| True negatives | 5,621 |
| False positives | 1,202 |
| False negatives | 1,324 |
| True positives | 1,391 |

Average Precision exceeds the random-ranking reference
but is 0.130553 lower than Logistic Regression.

## Comparison with Logistic Regression

| Metric | Logistic Regression | KNN |
|---|---:|---:|
| Average Precision | 0.646751 | 0.516198 |
| ROC-AUC | 0.795291 | 0.721897 |
| Precision | 0.630783 | 0.536444 |
| Recall | 0.522284 | 0.512339 |
| F1 | 0.571429 | 0.524115 |

Logistic Regression leads across these validation metrics.

KNN's probability estimates have limited resolution
because five uniformly weighted neighbors yield
probabilities in increments of 0.2.

These observations do not establish that KNN will
underperform under other hyperparameter settings.

## Validation and Testing

- Twelve dedicated KNN tests passed.
- Complete BuyerPulse test suite: 177 passed.
- Training-only scaler statistics verified.
- Embargo and test observations excluded.
- Chronological training/validation separation checked.
- Invalid neighbor counts rejected.

## Reproduction

From the repository root, activate the virtual
environment and ensure the locally generated training
CSV is available.

Run:

`python -c "import pandas as pd; from src.train import train_knn; df = pd.read_csv('data/processed/buyerpulse_training.csv'); print(train_knn(df)[1])"`

Then:

`python -m pytest -q`

## Limitations and Next Steps

- KNN hyperparameters have not been tuned.
- Neighbor count and weighting may affect performance.
- Distance-based models may be sensitive to feature distributions.
- Customer snapshots are not independent observations.
- Compare against Decision Tree on the same validation data.
- Keep the test partition untouched until model selection.

No customer-level predictions or identifiers
are included in this document.
