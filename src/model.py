
"""Reproducible baseline model definitions for BuyerPulse.

Model construction is separate from data preparation, fitting,
and evaluation to keep the ML workflow modular.
"""

from sklearn.linear_model import LogisticRegression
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
