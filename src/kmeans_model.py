
"""K-Means customer segmentation baseline for BuyerPulse.

Uses the same training-only customer snapshot and feature
preprocessing as the existing Gaussian Mixture Model.

Preprocessing:
- log1p transformation
- StandardScaler
- KMeans clustering

Target labels, validation, embargo, and held-out test
observations are excluded.
"""

from numbers import Integral

import numpy as np

from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.gmm_model import prepare_gmm_features
from src.model import FEATURE_COLUMNS, RANDOM_STATE


def build_kmeans_pipeline(
    n_clusters: int = 3,
    n_init: int = 10,
    max_iter: int = 300,
) -> Pipeline:
    """Build an unfitted K-Means clustering pipeline."""

    for name, value in (
        ("n_clusters", n_clusters),
        ("n_init", n_init),
        ("max_iter", max_iter),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, Integral)
            or value < 1
        ):
            raise ValueError(
                f"{name} must be a positive integer."
            )

    return Pipeline(
        steps=[
            (
                "log_transform",
                FunctionTransformer(
                    np.log1p,
                    validate=False,
                ),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
            (
                "kmeans",
                KMeans(
                    n_clusters=int(n_clusters),
                    init="k-means++",
                    n_init=int(n_init),
                    max_iter=int(max_iter),
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def fit_kmeans(
    dataset,
    n_clusters: int = 3,
    n_init: int = 10,
    max_iter: int = 300,
):
    """Fit K-Means on unique latest-month training customers."""

    snapshot = prepare_gmm_features(dataset)

    if n_clusters > len(snapshot):
        raise ValueError(
            "n_clusters exceeds customer count."
        )

    model = build_kmeans_pipeline(
        n_clusters=n_clusters,
        n_init=n_init,
        max_iter=max_iter,
    )

    X = snapshot.loc[
        :,
        list(FEATURE_COLUMNS),
    ]

    model.fit(X)

    return model, snapshot
