
"""Reproducible model definitions for BuyerPulse.

Model construction is separate from data preparation, fitting,
and evaluation to keep the ML workflow modular.
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


FEATURE_COLUMNS = (
    "recency_days",
    "frequency",
    "monetary",
    "average_order_value",
    "avg_days_between_orders",
    "purchase_frequency_30d",
    "unique_products",
)

TARGET_COLUMN = "repeat_purchase_60d"
PARTITION_COLUMN = "partition"
RANDOM_STATE = 42


def build_logistic_regression_pipeline() -> Pipeline:
    """Build an unfitted Logistic Regression baseline pipeline.

    StandardScaler learns scaling statistics only during fit().
    The training workflow must fit exclusively on the
    chronological training partition.
    """
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def build_knn_pipeline(n_neighbors: int = 5) -> Pipeline:
    """Build an unfitted KNN classifier pipeline.

    KNN uses distances between observations, so numerical
    features must be standardized before classification.
    """
    if (
        isinstance(n_neighbors, bool)
        or not isinstance(n_neighbors, int)
        or n_neighbors < 1
    ):
        raise ValueError(
            "n_neighbors must be a positive integer."
        )

    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                KNeighborsClassifier(
                    n_neighbors=n_neighbors,
                    weights="uniform",
                    metric="minkowski",
                    p=2,
                ),
            ),
        ]
    )


def build_decision_tree_pipeline(
    max_depth: int = 5,
    min_samples_leaf: int = 20,
) -> Pipeline:
    """Build an unfitted, regularized Decision Tree baseline."""
    if (
        isinstance(max_depth, bool)
        or not isinstance(max_depth, int)
        or max_depth < 1
    ):
        raise ValueError(
            "max_depth must be a positive integer."
        )

    if (
        isinstance(min_samples_leaf, bool)
        or not isinstance(min_samples_leaf, int)
        or min_samples_leaf < 1
    ):
        raise ValueError(
            "min_samples_leaf must be a positive integer."
        )

    return Pipeline(
        steps=[
            (
                "classifier",
                DecisionTreeClassifier(
                    criterion="gini",
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def build_random_forest_pipeline(
    n_estimators: int = 200,
    max_depth: int = 8,
    min_samples_leaf: int = 20,
) -> Pipeline:
    """Build an unfitted, reproducible Random Forest pipeline.

    Each tree uses bootstrap sampling of training observations.
    Random feature selection is applied at each split.

    No feature scaling is necessary for Random Forest.

    The calling training workflow must fit this pipeline
    only on the chronological training partition.
    """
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

    return Pipeline(
        steps=[
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    criterion="gini",
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    max_features="sqrt",
                    bootstrap=True,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
