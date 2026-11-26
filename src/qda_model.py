
"""Quadratic Discriminant Analysis baseline for BuyerPulse.

Uses training-only feature scaling and regularized
class-specific covariance estimation.

Reuses the existing chronological training and
validation evaluation workflow.

Embargo and held-out test observations are excluded.
"""

import math
from numbers import Real

from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.train import _train_and_evaluate


def build_qda_pipeline(
    reg_param: float = 0.1,
) -> Pipeline:
    """Build an unfitted, regularized QDA pipeline.

    Parameters
    ----------
    reg_param:
        Covariance regularization parameter between
        0 and 1, inclusive.

        0 means no regularization.
        1 gives maximum regularization toward identity
        in the standardized feature space.
    """

    if (
        isinstance(reg_param, bool)
        or not isinstance(reg_param, Real)
        or not math.isfinite(reg_param)
        or not 0 <= reg_param <= 1
    ):
        raise ValueError(
            "reg_param must be a finite number "
            "between 0 and 1."
        )

    classifier = QuadraticDiscriminantAnalysis(
        reg_param=reg_param,
        store_covariance=True,
    )

    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", classifier),
        ]
    )


def train_qda(
    dataset,
    reg_param: float = 0.1,
):
    """Fit QDA on train and evaluate on validation only."""

    model = build_qda_pipeline(
        reg_param=reg_param,
    )

    return _train_and_evaluate(
        dataset,
        model,
    )
