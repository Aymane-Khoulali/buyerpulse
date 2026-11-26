
"""Tests for BuyerPulse K-Means customer segmentation."""

import numpy as np
import pandas as pd
import pytest

from sklearn.cluster import KMeans
from sklearn.exceptions import NotFittedError
from sklearn.preprocessing import StandardScaler

from src.kmeans_model import (
    build_kmeans_pipeline,
    fit_kmeans,
)
from src.model import FEATURE_COLUMNS
from tests.test_gmm import make_gmm_dataset


def snapshot_features(snapshot):
    """Return purchasing features in the expected order."""
    return snapshot.loc[:, list(FEATURE_COLUMNS)]


def test_kmeans_pipeline_configuration():
    model = build_kmeans_pipeline()

    assert list(model.named_steps) == [
        "log_transform",
        "scaler",
        "kmeans",
    ]

    assert isinstance(
        model.named_steps["scaler"],
        StandardScaler,
    )

    estimator = model.named_steps["kmeans"]

    assert isinstance(estimator, KMeans)
    assert estimator.n_clusters == 3
    assert estimator.init == "k-means++"
    assert estimator.n_init == 10
    assert estimator.max_iter == 300
    assert estimator.random_state == 42

    with pytest.raises(NotFittedError):
        model.predict(
            np.zeros((2, len(FEATURE_COLUMNS)))
        )


@pytest.mark.parametrize(
    "n_clusters",
    [1, 2, 3, 5],
)
def test_kmeans_accepts_valid_cluster_counts(n_clusters):
    model = build_kmeans_pipeline(
        n_clusters=n_clusters,
    )

    assert (
        model.named_steps["kmeans"].n_clusters
        == n_clusters
    )


@pytest.mark.parametrize(
    "invalid",
    [0, -1, 1.5, True, False, None, "three"],
)
def test_kmeans_rejects_invalid_cluster_counts(invalid):
    with pytest.raises(
        ValueError,
        match="n_clusters",
    ):
        build_kmeans_pipeline(n_clusters=invalid)


@pytest.mark.parametrize(
    "parameter",
    ["n_init", "max_iter"],
)
@pytest.mark.parametrize(
    "invalid",
    [0, -1, True, None, "invalid"],
)
def test_kmeans_rejects_invalid_iteration_settings(
    parameter,
    invalid,
):
    with pytest.raises(ValueError, match=parameter):
        build_kmeans_pipeline(
            **{parameter: invalid}
        )


def test_kmeans_fits_and_returns_unique_customers():
    dataset = make_gmm_dataset()

    model, snapshot = fit_kmeans(dataset)

    assert len(snapshot) == 30
    assert snapshot["Customer ID"].is_unique
    assert set(snapshot["partition"]) == {"train"}

    assert set(snapshot["ObservationDate"]) == {
        pd.Timestamp("2011-01-01")
    }

    estimator = model.named_steps["kmeans"]

    assert estimator.cluster_centers_.shape == (
        3,
        len(FEATURE_COLUMNS),
    )

    assert np.isfinite(
        estimator.cluster_centers_
    ).all()


def test_kmeans_produces_valid_assignments():
    dataset = make_gmm_dataset()

    model, snapshot = fit_kmeans(dataset)

    labels = model.predict(
        snapshot_features(snapshot)
    )

    assert labels.shape == (30,)
    assert labels.dtype.kind in ("i", "u")
    assert labels.min() >= 0
    assert labels.max() < 3

    assert np.isfinite(
        model.named_steps["kmeans"].inertia_
    )


def test_kmeans_scaler_uses_log_transformed_training():
    dataset = make_gmm_dataset()

    model, snapshot = fit_kmeans(dataset)

    transformed = np.log1p(
        snapshot_features(snapshot).to_numpy()
    )

    scaler = model.named_steps["scaler"]

    np.testing.assert_allclose(
        scaler.mean_,
        transformed.mean(axis=0),
    )

    np.testing.assert_allclose(
        scaler.var_,
        transformed.var(axis=0),
    )


def test_kmeans_excludes_validation_embargo_and_test():
    dataset = make_gmm_dataset()

    model_a, snapshot_a = fit_kmeans(dataset)

    modified = dataset.copy()

    excluded = modified["partition"].ne("train")

    modified.loc[
        excluded,
        list(FEATURE_COLUMNS),
    ] = 500000

    modified.loc[
        excluded,
        "repeat_purchase_60d",
    ] = 0

    model_b, snapshot_b = fit_kmeans(modified)

    np.testing.assert_array_equal(
        model_a.predict(snapshot_features(snapshot_a)),
        model_b.predict(snapshot_features(snapshot_b)),
    )

    np.testing.assert_allclose(
        model_a.named_steps["kmeans"].cluster_centers_,
        model_b.named_steps["kmeans"].cluster_centers_,
    )


def test_kmeans_does_not_use_target_labels():
    dataset = make_gmm_dataset()

    model_a, snapshot_a = fit_kmeans(dataset)

    modified = dataset.copy()
    modified["repeat_purchase_60d"] = np.nan

    model_b, snapshot_b = fit_kmeans(modified)

    np.testing.assert_array_equal(
        model_a.predict(snapshot_features(snapshot_a)),
        model_b.predict(snapshot_features(snapshot_b)),
    )


def test_kmeans_is_reproducible():
    dataset = make_gmm_dataset()

    model_a, snapshot_a = fit_kmeans(dataset)
    model_b, snapshot_b = fit_kmeans(dataset)

    np.testing.assert_array_equal(
        model_a.predict(snapshot_features(snapshot_a)),
        model_b.predict(snapshot_features(snapshot_b)),
    )

    np.testing.assert_allclose(
        model_a.named_steps["kmeans"].cluster_centers_,
        model_b.named_steps["kmeans"].cluster_centers_,
    )


def test_kmeans_rejects_too_many_clusters():
    dataset = make_gmm_dataset()

    with pytest.raises(
        ValueError,
        match="customer count",
    ):
        fit_kmeans(
            dataset,
            n_clusters=31,
        )


def test_kmeans_reuses_gmm_feature_validation():
    dataset = make_gmm_dataset()

    index = dataset.index[
        dataset["ObservationDate"].eq("2011-01-01")
    ][0]

    dataset["monetary"] = dataset["monetary"].astype(float)
    dataset.loc[index, "monetary"] = np.inf

    with pytest.raises(
        ValueError,
        match="finite",
    ):
        fit_kmeans(dataset)


def test_kmeans_does_not_modify_input():
    dataset = make_gmm_dataset()
    original = dataset.copy(deep=True)

    fit_kmeans(dataset)

    pd.testing.assert_frame_equal(
        dataset,
        original,
    )
