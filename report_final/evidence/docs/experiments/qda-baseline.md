
# BuyerPulse — Quadratic Discriminant Analysis Baseline

## 1. Objective

Evaluate Quadratic Discriminant Analysis (QDA) for
predicting whether an existing customer makes another
purchase within the following 60 days.

Compare regularized QDA with Linear Discriminant
Analysis (LDA), Logistic Regression, and the existing
advanced ensemble models.

## 2. Experimental Protocol

Dataset:
`data/processed/buyerpulse_training.csv`

- Training snapshots: 32,873
- Validation snapshots: 9,538
- Training period: April 2010–January 2011
- Validation period: April–May 2011
- Prediction horizon: 60 days
- Historical purchasing features: 7
- Primary metric: Average Precision
- Classification threshold: 0.5
- Scikit-learn version: 1.9.1

The existing chronological train/validation split
was preserved.

Embargo and held-out test observations were excluded
from all fitting and validation-based model selection.

No customer-level predictions or datasets were exported.

## 3. Model Configuration

The pipeline consists of:

1. StandardScaler
2. QuadraticDiscriminantAnalysis

| Parameter | Value |
|---|---|
| reg_param | 0.1 |
| store_covariance | True |
| class priors | Estimated from training data |
| feature scaling | StandardScaler |
| covariance model | Separate covariance per class |

This experiment evaluates one fixed, regularized QDA
configuration rather than a hyperparameter search.

Regularization reduces sensitivity to singular or
poorly conditioned class-specific covariance estimates.

The scaler is fitted exclusively on training data.

## 4. Validation Results

| Metric | QDA |
|---|---:|
| Average Precision | 0.623180 |
| ROC-AUC | 0.784948 |
| Precision | 0.708219 |
| Recall | 0.380847 |
| F1 | 0.495329 |
| True negatives | 6,397 |
| False positives | 426 |
| False negatives | 1,681 |
| True positives | 1,034 |

Validation samples: **9,538**

## 5. Comparison with LDA

| Metric | LDA | QDA |
|---|---:|---:|
| Average Precision | 0.636540 | 0.623180 |
| ROC-AUC | 0.790215 | 0.784948 |
| Precision | 0.696896 | 0.708219 |
| Recall | 0.421731 | 0.380847 |
| F1 | 0.525470 | 0.495329 |
| False positives | 498 | 426 |
| False negatives | 1,570 | 1,681 |

QDA achieved an Average Precision approximately
0.013360 lower than LDA.

At the fixed 0.5 threshold, QDA produced:

- 72 fewer false positives
- 111 more false negatives

QDA achieved higher precision but lower recall.

The more flexible quadratic decision boundary did
not improve validation ranking performance for this
particular regularized configuration.

## 6. Class Priors

Estimated from the training partition:

| Class | Prior probability |
|---|---:|
| 0 — No repeat purchase | 0.615186 |
| 1 — Repeat purchase | 0.384814 |

These values describe class prevalence within the
training observations, not the validation or test
partitions.

## 7. Covariance Analysis

QDA estimated separate 7-by-7 covariance matrices
for the two target classes.

Both matrices contained finite values.

### Class 0 covariance diagonal

| Feature | Diagonal value |
|---|---:|
| recency_days | 1.137576 |
| frequency | 0.266874 |
| monetary | 0.156774 |
| average_order_value | 1.161099 |
| avg_days_between_orders | 1.172922 |
| purchase_frequency_30d | 0.468199 |
| unique_products | 0.456029 |

Minimum covariance eigenvalue: **0.114338**

### Class 1 covariance diagonal

| Feature | Diagonal value |
|---|---:|
| recency_days | 0.624031 |
| frequency | 2.016516 |
| monetary | 2.301954 |
| average_order_value | 0.735668 |
| avg_days_between_orders | 0.721282 |
| purchase_frequency_30d | 1.732707 |
| unique_products | 1.721728 |

Minimum covariance eigenvalue: **0.375513**

Both minimum eigenvalues were positive.

This indicates positive-definite regularized
covariance estimates in the fitted experiment.

It does not independently establish good numerical
conditioning or the validity of Gaussian assumptions.

## 8. Automated Verification

Implementation:

- `src/qda_model.py`
- `tests/test_qda.py`

Implementation commit: `0fe9e4e`

Verification results:

- 27 dedicated QDA tests passed.
- 412 total BuyerPulse tests passed.
- Valid class probabilities verified.
- Class-specific covariance matrices inspected.
- Training-only scaling verified.
- Embargo/test isolation verified.
- Reproducibility verified.
- Invalid regularization values rejected.
- Missing and nonfinite features rejected.
- Invalid binary targets rejected.
- Date-overlap protection verified.
- Input dataset immutability verified.

## 9. Updated Validation Leaderboard

| Rank | Model | Validation AP |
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
| 10 | QDA | 0.623180 |

These rankings describe validation performance only.

The held-out test partition has not been evaluated.

## 10. Limitations

- QDA assumes approximately Gaussian class-conditional
  feature distributions.
- Class-specific covariance estimates may be sensitive
  to correlated or heavily skewed purchasing features.
- Only one regularization setting was evaluated.
- No dedicated monthly QDA robustness assessment exists.
- No customer-clustered confidence intervals were computed.
- The fixed classification threshold may not be optimal.
- Reusing validation for many comparisons can introduce
  model-selection bias.
- No held-out test evaluation was conducted.

## 11. Conclusion

Regularized QDA achieved validation Average Precision
of **0.623180**.

It performed below regularized LDA on Average Precision
but achieved higher precision at threshold 0.5.

This result demonstrates that greater model flexibility
does not guarantee stronger generalization performance.

QDA adds a useful nonlinear generative classifier
to BuyerPulse's academic model comparison.

QDA is not currently a leading candidate for final
model selection.

Next: Gaussian Mixture Models (GMM) and
Expectation-Maximization (EM).

No held-out test evaluation was conducted.
