
# BuyerPulse — XGBoost Baseline Experiment

## 1. Objective

Evaluate XGBoost as a gradient-boosted tree ensemble for
predicting customer repeat purchases within 60 days.

Compare XGBoost against Random Forest and the other
previously evaluated BuyerPulse models.

## 2. Experimental Protocol

- Training snapshots: 32,873
- Validation snapshots: 9,538
- Features: 7 historical numerical purchasing features
- Primary metric: Average Precision (AP)
- Classification threshold: 0.5
- Random state: 42
- Python: 3.12.15
- XGBoost: 3.4.1

All models use the chronological train/validation split.

Embargo and held-out test partitions are excluded from
fitting, validation scoring, and model selection.

This experiment evaluates one initial XGBoost configuration,
not an optimized hyperparameter search.

## 3. Model Configuration

Algorithm: XGBClassifier

| Parameter | Value |
|---|---|
| objective | binary:logistic |
| n_estimators | 200 |
| max_depth | 4 |
| learning_rate | 0.05 |
| min_child_weight | 5.0 |
| subsample | 0.8 |
| colsample_bytree | 0.8 |
| reg_lambda | 1.0 |
| tree_method | hist |
| eval_metric | logloss |
| random_state | 42 |
| n_jobs | 4 |

XGBoost uses gradient-boosted decision trees with
regularization and row/feature subsampling.

The internal training metric is log loss, while external
model comparison uses Average Precision.

No early stopping or validation-based training was used.

## 4. Validation Results

| Metric | XGBoost |
|---|---:|
| Average Precision | 0.664194 |
| ROC-AUC | 0.795470 |
| Precision | 0.701254 |
| Recall | 0.453039 |
| F1 | 0.550459 |
| True negatives | 6,299 |
| False positives | 524 |
| False negatives | 1,485 |
| True positives | 1,230 |

The results were computed on 9,538 validation snapshots.

## 5. Comparison with Random Forest

| Metric | Random Forest | XGBoost |
|---|---:|---:|
| Average Precision | 0.664222 | 0.664194 |
| ROC-AUC | 0.795183 | 0.795470 |
| Precision | 0.677419 | 0.701254 |
| Recall | 0.487293 | 0.453039 |
| F1 | 0.566838 | 0.550459 |
| False positives | 630 | 524 |
| False negatives | 1,392 | 1,485 |

The absolute validation AP difference is approximately
0.000028 in favor of Random Forest.

This difference is negligible and does not establish a
meaningful advantage in generalization performance.

XGBoost has slightly higher ROC-AUC and higher precision
at threshold 0.5, while Random Forest has higher recall
and F1.

XGBoost produces 106 fewer false positives but 93
additional false negatives.

The models therefore exhibit different operational
tradeoffs despite nearly identical ranking performance.

## 6. Feature Importances

Built-in XGBoost feature importance values:

| Feature | Importance |
|---|---:|
| frequency | 0.516346 |
| monetary | 0.170205 |
| avg_days_between_orders | 0.117038 |
| recency_days | 0.079420 |
| purchase_frequency_30d | 0.055862 |
| unique_products | 0.031213 |
| average_order_value | 0.029916 |

Historical purchase frequency has the highest reported
importance in this fitted XGBoost model.

Importance values are descriptive, not causal.

Because Random Forest and XGBoost compute impurity/gain
importance differently, their percentages should not
be directly compared as equivalent measures.

## 7. Automated Verification

Implementation files:

- requirements.txt
- src/xgboost_model.py
- tests/test_xgboost.py

Verification results:

- 28 dedicated XGBoost tests passed.
- 336 total BuyerPulse tests passed.
- Reproducibility verified on synthetic data.
- Exclusion of embargo/test observations verified.
- Input validation and probability outputs tested.
- Feature importance availability verified.
- No existing regression tests failed.

Implementation commit: 40bd0c4

## 8. macOS Setup and Reproducibility

XGBoost is pinned in requirements.txt:

`xgboost==3.4.1`

On macOS, the XGBoost native library may require
the OpenMP runtime provided by Homebrew.

Install it with:

`HOMEBREW_NO_AUTO_UPDATE=1 brew install libomp`

Verify with:

`python -c "import xgboost; print(xgboost.__version__)"`

In the verified Apple Silicon environment,
libomp version 23.1.6 was installed successfully.

This native dependency is external to Python's pip
requirements and must be documented for reproducibility.

## 9. Current Validation Leaderboard

| Rank | Model | Validation AP |
|---|---|---:|
| 1 | Random Forest | 0.664222 |
| 2 | XGBoost | 0.664194 |
| 3 | AdaBoost | 0.653275 |
| 4 | Bagging | 0.651812 |
| 5 | Logistic Regression | 0.646751 |
| 6 | Tuned KNN | 0.630841 |
| 7 | Tuned Decision Tree | 0.625835 |

Random Forest remains the numerical AP leader, but
XGBoost has essentially matched its validation score.

Both models remain strong candidates for final selection.

## 10. Limitations

- Only one XGBoost configuration was evaluated.
- No XGBoost hyperparameter tuning was performed.
- Multiple validation experiments create selection bias.
- Repeated customer snapshots are not fully independent.
- No uncertainty intervals were computed.
- No model-specific monthly robustness assessment exists yet.
- The fixed classification threshold may not be optimal.
- Probability calibration has not been evaluated.
- No held-out test evaluation was conducted.

## 11. Next Steps

1. Commit the XGBoost experiment report.
2. Implement leakage-safe chronological stacking.
3. Compare stacked predictions against individual models.
4. Review temporal robustness and operational tradeoffs.
5. Freeze the final model configuration.
6. Evaluate on the untouched test set only after selection.

Random Forest and XGBoost have nearly identical
validation Average Precision.

Final model selection remains open.

No customer-level predictions or datasets were exported.
