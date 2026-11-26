
"""Bootstrap aggregation model for BuyerPulse.

Bagging trains multiple decision trees using resampled
training observations and aggregates their predictions.

All fitting and validation are delegated to the existing
chronological training workflow.
"""

from sklearn.ensemble import BaggingClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.model import RANDOM_STATE
from src.train import _train_and_evaluate


def build_bagging_pipeline(
    n_estimators: int = 200,
    max_depth: int = 8,
    min_samples_leaf: int = 20,
) -> Pipeline:
    """Build an unfitted bootstrap bagging pipeline."""

    for name, value in (
        ("n_estimators", n_estimators),
        ("max_depth", max_depth),
        ("min_samples_leaf", min_samples_leaf),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 1
        ):
            raise ValueError(
                f"{name} must be a positive integer."
            )

    base_tree = DecisionTreeClassifier(
        criterion="gini",
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=RANDOM_STATE,
    )

    bagging = BaggingClassifier(
        estimator=base_tree,
        n_estimators=n_estimators,
        max_samples=1.0,
        max_features=1.0,
        bootstrap=True,
        bootstrap_features=False,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    return Pipeline(
        steps=[
            ("classifier", bagging),
        ]
    )


def train_bagging(
    dataset,
    n_estimators: int = 200,
    max_depth: int = 8,
    min_samples_leaf: int = 20,
):
    """Train Bagging and evaluate on validation only."""

    model = build_bagging_pipeline(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
    )

    return _train_and_evaluate(dataset, model)
