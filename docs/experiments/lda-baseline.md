
# BuyerPulse — Linear Discriminant Analysis Baseline

## 1. Objective

Evaluate Linear Discriminant Analysis (LDA) for predicting
whether an existing customer makes another purchase within
the following 60 days.

Compare regularized LDA with the existing Logistic Regression
baseline and advanced ensemble classifiers.

## 2. Experimental Protocol

Dataset:
`data/processed/buyerpulse_training.csv`

- Training snapshots: 32,873
- Validation snapshots: 9,538
- Training period: April 2010–January 2011
- Validation period: April–May 2011
- Prediction horizon: 60 days
- Number of historical purchasing features: 7
- Primary model-comparison metric: Average Precision
- Classification threshold: 0.5
- Scikit-learn version: 1.9.1

All fitting was restricted to the chronological training
partition.

The embargo and held-out test partitions were excluded from
model fitting and validation-based model comparison.

No customer-level predictions or dataset exports were made.

## 3. Model Configuration

The pipeline contains:

1. StandardScaler
2. LinearDiscriminantAnalysis

Estimator configuration:

| Parameter | Value |
|---|---|
| solver | lsqr |
| shrinkage | auto |
| covariance model | Shared class covariance |
| class priors | Estimated from training observations |
| preprocessing | StandardScaler |

The automatic covariance shrinkage provides regularization
for covariance estimation.

This is a regularized LDA baseline rather than an
unregularized LDA configuration.

The scaler learns its parameters exclusively from training
observations because it is fitted inside the pipeline.

## 4. Validation Results

| Metric | LDA |
|---|---:|
| Average Precision | 0.636540 |
| ROC-AUC | 0.790215 |
| Precision | 0.696896 |
| Recall | 0.421731 |
| F1 | 0.525470 |
| True negatives | 6,325 |
| False positives | 498 |
| False negatives | 1,570 |
| True positives | 1,145 |

The metrics were calculated on 9,538 validation snapshots.

## 5. Comparison with Logistic Regression

| Metric | Logistic Regression | LDA |
|---|---:|---:|
| Average Precision | 0.646751 | 0.636540 |
| ROC-AUC | 0.795291 | 0.790215 |
| Precision | 0.630783 | 0.696896 |
| Recall | 0.522284 | 0.421731 |
| F1 | 0.571429 | 0.525470 |

Logistic Regression outperformed LDA on validation
Average Precision by approximately 0.010211.

At threshold 0.5, LDA produced higher precision but
lower recall and F1.

This demonstrates that classifiers with linear decision
boundaries may yield different scores and classification
tradeoffs because their underlying statistical assumptions
and estimation procedures differ.

## 6. Model Coefficients

Coefficients were extracted from the fitted LDA estimator
after StandardScaler preprocessing.

| Feature | Coefficient |
|---|---:|
| recency_days | -0.463355 |
| frequency | 0.383387 |
| monetary | -0.106298 |
| average_order_value | 0.060524 |
| avg_days_between_orders | -0.046654 |
| purchase_frequency_30d | 0.014008 |
| unique_products | 0.248054 |

The strongest negative coefficient was associated with
recency, while purchase frequency and unique product
variety had positive coefficients.

Because features may be correlated, coefficients should
not be interpreted independently or causally.

## 7. Automated Verification

Implementation:

- `src/lda_model.py`
- `tests/test_lda.py`

Implementation commit: `1cf10d2`

Verification results:

- 26 dedicated LDA tests passed.
- 385 complete BuyerPulse tests passed.
- Valid probabilities and fitted coefficients verified.
- Reproducibility verified.
- Training-only scaling verified.
- Embargo/test isolation verified.
- Invalid targets and features rejected.
- Date overlap rejected.
- Input dataset immutability verified.

## 8. Current Validation Leaderboard

| Rank | Model | Average Precision |
|---|---|---:|
| 1 | Chronological Stacking | 0.667131 |
| 2 | Random Forest | 0.664222 |
| 3 | XGBoost | 0.664194 |
| 4 | AdaBoost | 0.653275 |
| 5 | Bagging | 0.651812 |
| 6 | Logistic Regression | 0.646751 |
| 7 | LDA | 0.636540 |
| 8 | Tuned KNN | 0.630841 |
| 9 | Tuned Decision Tree | 0.625835 |

These are validation results only.

The held-out test set remains untouched.

## 9. Limitations

- LDA assumes approximately Gaussian class-conditional
  feature distributions and a shared covariance matrix.
- BuyerPulse purchasing features may be skewed.
- Correlated purchasing features can affect coefficients.
- Only one regularized LDA configuration was evaluated.
- No separate monthly LDA robustness assessment exists yet.
- No customer-clustered uncertainty intervals were computed.
- Repeated comparisons on the same validation window may
  introduce model-selection bias.
- The default classification threshold may not be optimal.
- No held-out test evaluation was performed.

## 10. Conclusion

Regularized LDA achieved validation Average Precision
of **0.636540**.

It performed below the existing Logistic Regression
baseline on the primary ranking metric but achieved
higher precision at threshold 0.5.

The experiment adds a useful generative probabilistic
classification approach to the BuyerPulse model comparison.

LDA is not currently the leading candidate for final
model selection.

Next: Quadratic Discriminant Analysis (QDA).

No held-out test evaluation was conducted.
