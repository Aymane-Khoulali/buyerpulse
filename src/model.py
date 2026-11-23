
"""Reproducible baseline model definitions for BuyerPulse.

Model construction is separate from data preparation, fitting,
and evaluation to keep the ML workflow modular.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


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
    The training workflow must fit this pipeline exclusively
    on the chronological training partition.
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

    The scaler and KNN classifier are fitted only on the
    chronological training partition by the training workflow.
    """
    if (
        isinstance(n_neighbors, bool)
        or not isinstance(n_neighbors, int)
        or n_neighbors < 1
    ):
        raise ValueError("n_neighbors must be a positive integer.")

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
