
"""Gaussian Mixture Model customer segmentation for BuyerPulse.

Uses one customer snapshot from the latest training month.

Preprocessing:
- log1p transformation for nonnegative purchasing features
- StandardScaler fitted exclusively on training observations

GaussianMixture fits component parameters using
Expectation-Maximization (EM).

No target labels, validation, embargo, or test data are
used to fit or select the clustering model.
"""

import math

import numpy as np
import pandas as pd

from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.model import FEATURE_COLUMNS, RANDOM_STATE


def prepare_gmm_features(dataset):
    """Select one latest-month training snapshot per customer."""

    required = {
        "Customer ID",
        "ObservationDate",
        "partition",
        *FEATURE_COLUMNS,
    }

    missing = required - set(dataset.columns)

    if missing:
        raise ValueError(
            f"Missing dataset columns: {sorted(missing)}"
        )

    training = dataset.loc[
        dataset["partition"].eq("train")
    ].copy()

    if training.empty:
        raise ValueError(
            "Training partition cannot be empty."
        )

    training["ObservationDate"] = pd.to_datetime(
        training["ObservationDate"],
        errors="raise",
    )

    if training["ObservationDate"].isna().any():
        raise ValueError(
            "Training observation dates cannot be missing."
        )

    latest_date = training["ObservationDate"].max()

    snapshot = training.loc[
        training["ObservationDate"].eq(latest_date)
    ].copy()

    if snapshot["Customer ID"].isna().any():
        raise ValueError(
            "Customer IDs cannot be missing."
        )

    if snapshot["Customer ID"].duplicated().any():
        raise ValueError(
            "Latest snapshot contains duplicate customers."
        )

    features = snapshot.loc[
        :,
        list(FEATURE_COLUMNS),
    ]

    for column in FEATURE_COLUMNS:
        if not pd.api.types.is_numeric_dtype(
            features[column]
        ):
            raise ValueError(
                f"{column} must be numeric."
            )

    values = features.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            "GMM features must be finite."
        )

    if (values < 0).any():
        raise ValueError(
            "GMM log1p features must be nonnegative."
        )

    return snapshot.reset_index(drop=True)


def build_gmm_pipeline(
    n_components: int = 3,
    covariance_type: str = "full",
    reg_covar: float = 1e-5,
    n_init: int = 3,
    max_iter: int = 300,
) -> Pipeline:
    """Build an unfitted Gaussian Mixture Model pipeline."""

    for name, value in (
        ("n_components", n_components),
        ("n_init", n_init),
        ("max_iter", max_iter),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 1
        ):
            raise ValueError(
                f"{name} must be a positive integer."
            )

    if covariance_type not in {
        "full",
        "tied",
        "diag",
        "spherical",
    }:
        raise ValueError(
            "Unsupported covariance_type."
        )

    if (
        isinstance(reg_covar, bool)
        or not isinstance(reg_covar, (int, float))
        or not math.isfinite(reg_covar)
        or reg_covar <= 0
    ):
        raise ValueError(
            "reg_covar must be finite and positive."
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
                "gmm",
                GaussianMixture(
                    n_components=n_components,
                    covariance_type=covariance_type,
                    reg_covar=reg_covar,
                    n_init=n_init,
                    max_iter=max_iter,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def fit_gmm(
    dataset,
    n_components: int = 3,
    covariance_type: str = "full",
    reg_covar: float = 1e-5,
    n_init: int = 3,
    max_iter: int = 300,
):
    """Fit GMM on latest-month training customer profiles."""

    snapshot = prepare_gmm_features(dataset)

    if n_components > len(snapshot):
        raise ValueError(
            "n_components exceeds customer count."
        )

    model = build_gmm_pipeline(
        n_components=n_components,
        covariance_type=covariance_type,
        reg_covar=reg_covar,
        n_init=n_init,
        max_iter=max_iter,
    )

    X = snapshot.loc[
        :,
        list(FEATURE_COLUMNS),
    ]

    model.fit(X)

    return model, snapshot
