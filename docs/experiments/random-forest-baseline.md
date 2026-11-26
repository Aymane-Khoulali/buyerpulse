
# BuyerPulse — Random Forest Baseline Experiment

## 1. Objective

Evaluate Random Forest as the first advanced ensemble model
for predicting repeat purchases within 60 days.

Compare its validation performance against the previously
selected Logistic Regression baseline.

## 2. Experimental Protocol

- Training observations: 32,873
- Validation observations: 9,538
- Primary metric: Average Precision (AP)
- Classification threshold: 0.5
- Features: 7 historical customer purchasing features
- Random state: 42

Models are trained exclusively on the chronological training
partition and evaluated on the validation partition.

Embargo and held-out test observations remain excluded.

## 3. Model Configuration

Algorithm: RandomForestClassifier

| Parameter | Value |
|---|---|
| n_estimators | 200 |
| criterion | gini |
| max_depth | 8 |
| min_samples_leaf | 20 |
| max_features | sqrt |
| bootstrap | True |
| random_state | 42 |
| n_jobs | -1 |

This is an initial predefined configuration, not an
optimized hyperparameter configuration.

Random Forest uses bootstrap samples and randomized feature
selection to train an ensemble of decision trees.

No feature scaling is required.

## 4. Validation Results

| Metric | Random Forest |
|---|---:|
| Average Precision | 0.664222 |
| ROC-AUC | 0.795183 |
| Precision | 0.677419 |
| Recall | 0.487293 |
| F1 | 0.566838 |
| True negatives | 6,193 |
| False positives | 630 |
| False negatives | 1,392 |
| True positives | 1,323 |

## 5. Comparison with Logistic Regression

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Average Precision | 0.646751 | 0.664222 |
| ROC-AUC | 0.795291 | 0.795183 |
| Precision | 0.630783 | 0.677419 |
| Recall | 0.522284 | 0.487293 |
| F1 | 0.571429 | 0.566838 |
| False positives | 830 | 630 |
| False negatives | 1,297 | 1,392 |

Random Forest improves validation Average Precision by
approximately 0.017471, equivalent to roughly 2.70%
relative improvement.

At the fixed threshold of 0.5, Random Forest reduces
false positives by 200 but produces 95 additional
false negatives.

The improvement in ranking performance does not imply
better performance on every classification metric.

## 6. Feature Importances

Impurity-based feature importances:

| Feature | Importance |
|---|---:|
| frequency | 0.256058 |
| monetary | 0.223343 |
| avg_days_between_orders | 0.203845 |
| recency_days | 0.121262 |
| unique_products | 0.106889 |
| average_order_value | 0.048563 |
| purchase_frequency_30d | 0.040039 |

Purchase frequency, monetary spending, and average time
between orders have the highest impurity-based importances.

These values are descriptive model diagnostics and do not
establish causal effects.

Correlated features and impurity-based importance biases
must be considered when interpreting these rankings.

## 7. Automated Verification

Random Forest was integrated into the existing modeling
architecture through:

- src/model.py
- src/train.py
- tests/test_random_forest.py

Verification results:

- 18 dedicated Random Forest tests passed.
- 268 complete project tests passed.
- Invalid parameter values are rejected.
- Model reproducibility was tested.
- Embargo and test exclusion were tested.
- Missing and non-finite feature validation was tested.
- Chronological train/validation separation was tested.

Implementation commit: b1a039b

## 8. Current Model Leaderboard

| Rank | Model | Validation AP |
|---|---|---:|
| 1 | Random Forest | 0.664222 |
| 2 | Logistic Regression | 0.646751 |
| 3 | Tuned KNN | 0.630841 |
| 4 | Tuned Decision Tree | 0.625835 |

The leaderboard reflects observed performance on the
same validation partition.

Random Forest is the current provisional AP leader.

## 9. Limitations

- Only one Random Forest configuration was evaluated.
- No Random Forest hyperparameter tuning has been performed.
- Repeated validation experiments increase selection bias.
- Customer snapshots may be statistically dependent.
- Feature importances are not causal explanations.
- Probability calibration has not been assessed.
- No held-out test evaluation has been performed.
- No uncertainty intervals have been estimated.

## 10. Next Steps

1. Implement and evaluate Bagging Classifier.
2. Implement and evaluate AdaBoost.
3. Implement and evaluate XGBoost.
4. Investigate leakage-safe chronological stacking.
5. Compare all ensemble models using validation AP.
6. Review temporal robustness and operational tradeoffs.
7. Freeze the selected model before held-out testing.

Random Forest is currently the strongest observed
validation model, but final model selection remains open.

No customer-level predictions or raw data are exported
in this experiment report.
