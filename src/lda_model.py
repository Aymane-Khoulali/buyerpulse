
"""Linear Discriminant Analysis baseline for BuyerPulse.

Uses training-only feature scaling and automatic
covariance shrinkage.

Reuses the existing chronological training and
validation evaluation workflow.

Embargo and held-out test observations are excluded.
"""

import math
from numbers import Real

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.train import _train_and_evaluate


def build_lda_pipeline(
    shrinkage: str | float = "auto",
) -> Pipeline:
    """Build an unfitted, regularized LDA pipeline.

    Parameters
    ----------
    shrinkage:
        "auto" for automatic Ledoit-Wolf shrinkage,
        or a fixed value between 0 and 1.
    """

    if shrinkage != "auto":
        if (
            isinstance(shrinkage, bool)
            or not isinstance(shrinkage, Real)
            or not math.isfinite(shrinkage)
            or not 0 <= shrinkage <= 1
        ):
            raise ValueError(
                "shrinkage must be 'auto' or a finite "
                "number between 0 and 1."
            )

    classifier = LinearDiscriminantAnalysis(
        solver="lsqr",
        shrinkage=shrinkage,
    )

    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", classifier),
        ]
    )


def train_lda(
    dataset,
    shrinkage: str | float = "auto",
):
    """Fit LDA on train and evaluate on validation only."""

    model = build_lda_pipeline(
        shrinkage=shrinkage,
    )

    return _train_and_evaluate(
        dataset,
        model,
    )
