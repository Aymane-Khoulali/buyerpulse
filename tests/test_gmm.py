
"""Tests for BuyerPulse Gaussian Mixture customer segmentation."""

import numpy as np
import pandas as pd
import pytest

from sklearn.exceptions import NotFittedError
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from src.gmm_model import (
    build_gmm_pipeline,
    fit_gmm,
    prepare_gmm_features,
)
from src.model import FEATURE_COLUMNS


def make_gmm_dataset():
    """Build deterministic monthly customer snapshots."""

    rows = []

    for customer in range(1, 31):
        group = (customer - 1) // 10

        for month, date in enumerate(
            ["2010-12-01", "2011-01-01"]
        ):
            value = customer + month

            rows.append(
                {
                    "Customer ID": customer,
                    "ObservationDate": date,
                    "partition": "train",
                    "recency_days": 5 + group * 30 + value,
                    "frequency": 1 + group * 4 + value % 4,
                    "monetary": 100 + group * 800 + value * 10,
                    "average_order_value": 50 + group * 100 + value,
                    "avg_days_between_orders": group * 10 + value % 7,
                    "purchase_frequency_30d": group + value % 3,
                    "unique_products": 5 + group * 20 + value,
                    "repeat_purchase_60d": customer % 2,
                }
            )

    # These rows must never enter GMM training.
    for partition, date in [
        ("validation", "2011-04-01"),
        ("embargo", "2011-02-01"),
        ("test", "2011-08-01"),
    ]:
        rows.append(
            {
                "Customer ID": 999,
                "ObservationDate": date,
                "partition": partition,
                "recency_days": 999,
                "frequency": 999,
                "monetary": 999999,
                "average_order_value": 99999,
                "avg_days_between_orders": 999,
                "purchase_frequency_30d": 999,
                "unique_products": 999,
                "repeat_purchase_60d": 1,
            }
        )

    return pd.DataFrame(rows)


def snapshot_features(snapshot):
    return snapshot.loc[:, list(FEATURE_COLUMNS)]


def test_gmm_pipeline_configuration():
    model = build_gmm_pipeline()

    assert list(model.named_steps) == [
        "log_transform",
        "scaler",
        "gmm",
    ]

    assert isinstance(
        model.named_steps["scaler"],
        StandardScaler,
    )

    gmm = model.named_steps["gmm"]

    assert isinstance(gmm, GaussianMixture)
    assert gmm.n_components == 3
    assert gmm.covariance_type == "full"
    assert gmm.reg_covar == 1e-5
    assert gmm.n_init == 3
    assert gmm.max_iter == 300
    assert gmm.random_state == 42


@pytest.mark.parametrize(
    "invalid",
    [0, -1, 1.5, True, None, "three"],
)
def test_gmm_rejects_invalid_component_count(invalid):
    with pytest.raises(ValueError, match="n_components"):
        build_gmm_pipeline(n_components=invalid)


@pytest.mark.parametrize(
    "invalid",
    [0, -1, True, None, "invalid"],
)
def test_gmm_rejects_invalid_initializations(invalid):
    with pytest.raises(ValueError, match="n_init"):
        build_gmm_pipeline(n_init=invalid)


@pytest.mark.parametrize(
    "invalid",
    [0, -1, True, None, "invalid"],
)
def test_gmm_rejects_invalid_max_iterations(invalid):
    with pytest.raises(ValueError, match="max_iter"):
        build_gmm_pipeline(max_iter=invalid)


@pytest.mark.parametrize(
    "invalid",
    [0, -0.1, np.nan, np.inf, True, None],
)
def test_gmm_rejects_invalid_covariance_regularization(invalid):
    with pytest.raises(ValueError, match="reg_covar"):
        build_gmm_pipeline(reg_covar=invalid)


def test_gmm_rejects_invalid_covariance_type():
    with pytest.raises(ValueError, match="covariance_type"):
        build_gmm_pipeline(covariance_type="unknown")


def test_gmm_selects_latest_training_month():
    dataset = make_gmm_dataset()

    snapshot = prepare_gmm_features(dataset)

    assert len(snapshot) == 30
    assert snapshot["Customer ID"].nunique() == 30

    assert set(snapshot["partition"]) == {"train"}

    assert set(
        snapshot["ObservationDate"]
    ) == {pd.Timestamp("2011-01-01")}

    assert 999 not in snapshot["Customer ID"].values


def test_gmm_rejects_missing_columns():
    dataset = make_gmm_dataset().drop(columns=["monetary"])

    with pytest.raises(ValueError, match="Missing dataset columns"):
        prepare_gmm_features(dataset)


def test_gmm_rejects_empty_training_partition():
    dataset = make_gmm_dataset()

    dataset = dataset.loc[
        dataset["partition"].ne("train")
    ]

    with pytest.raises(ValueError, match="cannot be empty"):
        prepare_gmm_features(dataset)


def test_gmm_rejects_duplicate_customers():
    dataset = make_gmm_dataset()

    duplicated = dataset.loc[
        dataset["ObservationDate"].eq("2011-01-01")
    ].iloc[[0]]

    dataset = pd.concat(
        [dataset, duplicated],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="duplicate customers"):
        prepare_gmm_features(dataset)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -1])
def test_gmm_rejects_invalid_feature_values(bad_value):
    dataset = make_gmm_dataset()

    # Allow NaN and infinity in this intentionally invalid input.
    dataset["monetary"] = dataset["monetary"].astype(float)

    index = dataset.index[
        dataset["ObservationDate"].eq("2011-01-01")
    ][0]

    dataset.loc[index, "monetary"] = bad_value

    with pytest.raises(ValueError):
        prepare_gmm_features(dataset)


def test_gmm_fits_and_converges():
    dataset = make_gmm_dataset()

    model, snapshot = fit_gmm(dataset)

    gmm = model.named_steps["gmm"]

    assert len(snapshot) == 30
    assert gmm.converged_ is True
    assert 0 < gmm.n_iter_ <= 300
    assert np.isfinite(gmm.lower_bound_)
    assert np.isfinite(gmm.weights_).all()

    np.testing.assert_allclose(
        gmm.weights_.sum(),
        1.0,
    )


def test_gmm_membership_probabilities():
    dataset = make_gmm_dataset()

    model, snapshot = fit_gmm(dataset)

    probabilities = model.predict_proba(
        snapshot_features(snapshot)
    )

    assert probabilities.shape == (30, 3)
    assert np.isfinite(probabilities).all()
    assert (probabilities >= 0).all()
    assert (probabilities <= 1).all()

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-8,
    )


def test_gmm_scaler_uses_log_transformed_training():
    dataset = make_gmm_dataset()

    model, snapshot = fit_gmm(dataset)

    expected = np.log1p(
        snapshot_features(snapshot).to_numpy()
    )

    scaler = model.named_steps["scaler"]

    np.testing.assert_allclose(
        scaler.mean_,
        expected.mean(axis=0),
    )


def test_gmm_excludes_validation_embargo_and_test():
    dataset = make_gmm_dataset()

    model_a, snapshot_a = fit_gmm(dataset)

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

    model_b, snapshot_b = fit_gmm(modified)

    np.testing.assert_allclose(
        model_a.predict_proba(snapshot_features(snapshot_a)),
        model_b.predict_proba(snapshot_features(snapshot_b)),
    )


def test_gmm_does_not_use_target_labels():
    dataset = make_gmm_dataset()

    model_a, snapshot_a = fit_gmm(dataset)

    modified = dataset.copy()
    modified["repeat_purchase_60d"] = np.nan

    model_b, snapshot_b = fit_gmm(modified)

    np.testing.assert_allclose(
        model_a.predict_proba(snapshot_features(snapshot_a)),
        model_b.predict_proba(snapshot_features(snapshot_b)),
    )


def test_gmm_is_reproducible():
    dataset = make_gmm_dataset()

    model_a, snapshot_a = fit_gmm(dataset)
    model_b, snapshot_b = fit_gmm(dataset)

    np.testing.assert_allclose(
        model_a.predict_proba(snapshot_features(snapshot_a)),
        model_b.predict_proba(snapshot_features(snapshot_b)),
    )


def test_gmm_rejects_too_many_components():
    dataset = make_gmm_dataset()

    with pytest.raises(ValueError, match="customer count"):
        fit_gmm(dataset, n_components=31)


def test_gmm_does_not_modify_input():
    dataset = make_gmm_dataset()
    original = dataset.copy(deep=True)

    fit_gmm(dataset)

    pd.testing.assert_frame_equal(dataset, original)
