
"""Reproducible XGBoost classifier for BuyerPulse.

Uses the existing chronological training and evaluation workflow.
Only the training partition is used to fit the model.

The embargo and held-out test partitions remain excluded.
"""

import math

from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.model import RANDOM_STATE
from src.train import _train_and_evaluate


def build_xgboost_pipeline(
    n_estimators: int = 200,
    max_depth: int = 4,
    learning_rate: float = 0.05,
    min_child_weight: float = 5.0,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
) -> Pipeline:
    """Build an unfitted, regularized XGBoost pipeline."""

    for name, value in (
        ("n_estimators", n_estimators),
        ("max_depth", max_depth),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 1
        ):
            raise ValueError(
                f"{name} must be a positive integer."
            )

    for name, value in (
        ("learning_rate", learning_rate),
        ("min_child_weight", min_child_weight),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(
                f"{name} must be finite and positive."
            )

    for name, value in (
        ("subsample", subsample),
        ("colsample_bytree", colsample_bytree),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 < value <= 1
        ):
            raise ValueError(
                f"{name} must be between 0 and 1."
            )

    classifier = XGBClassifier(
        objective="binary:logistic",
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        min_child_weight=min_child_weight,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        reg_lambda=1.0,
        tree_method="hist",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=4,
    )

    return Pipeline(
        steps=[
            ("classifier", classifier),
        ]
    )


def train_xgboost(
    dataset,
    n_estimators: int = 200,
    max_depth: int = 4,
    learning_rate: float = 0.05,
    min_child_weight: float = 5.0,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
):
    """Fit XGBoost on train and evaluate on validation only."""

    model = build_xgboost_pipeline(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        min_child_weight=min_child_weight,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
    )

    return _train_and_evaluate(dataset, model)
