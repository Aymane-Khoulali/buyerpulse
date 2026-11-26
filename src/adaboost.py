
"""AdaBoost classification model for BuyerPulse.

Uses shallow decision trees as weak learners and the
existing chronological training/evaluation workflow.

No held-out test or embargo observations are used.
"""

import math

from sklearn.ensemble import AdaBoostClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.model import RANDOM_STATE
from src.train import _train_and_evaluate


def build_adaboost_pipeline(
    n_estimators: int = 200,
    learning_rate: float = 0.1,
    max_depth: int = 1,
) -> Pipeline:
    """Build an unfitted, reproducible AdaBoost pipeline."""

    if (
        isinstance(n_estimators, bool)
        or not isinstance(n_estimators, int)
        or n_estimators < 1
    ):
        raise ValueError(
            "n_estimators must be a positive integer."
        )

    if (
        isinstance(max_depth, bool)
        or not isinstance(max_depth, int)
        or max_depth < 1
    ):
        raise ValueError(
            "max_depth must be a positive integer."
        )

    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, (int, float))
        or not math.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError(
            "learning_rate must be finite and positive."
        )

    weak_learner = DecisionTreeClassifier(
        max_depth=max_depth,
        random_state=RANDOM_STATE,
    )

    classifier = AdaBoostClassifier(
        estimator=weak_learner,
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        random_state=RANDOM_STATE,
    )

    return Pipeline(
        steps=[
            ("classifier", classifier),
        ]
    )


def train_adaboost(
    dataset,
    n_estimators: int = 200,
    learning_rate: float = 0.1,
    max_depth: int = 1,
):
    """Fit AdaBoost on training; evaluate on validation only."""

    model = build_adaboost_pipeline(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
    )

    return _train_and_evaluate(dataset, model)
