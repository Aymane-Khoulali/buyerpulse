
"""Tests for BuyerPulse bootstrap Bagging Classifier."""

import numpy as np
import pytest

from sklearn.ensemble import BaggingClassifier
from sklearn.exceptions import NotFittedError
from sklearn.tree import DecisionTreeClassifier

from src.bagging import (
    build_bagging_pipeline,
    train_bagging,
)
from src.model import FEATURE_COLUMNS, RANDOM_STATE
from tests.test_random_forest import make_dataset


def small_bagging(dataset):
    """Train a small ensemble for fast synthetic tests."""
    return train_bagging(
        dataset,
        n_estimators=10,
        max_depth=4,
        min_samples_leaf=2,
    )


def test_bagging_factory_is_unfitted():
    model = build_bagging_pipeline()
    classifier = model.named_steps["classifier"]

    assert isinstance(classifier, BaggingClassifier)
    assert isinstance(
        classifier.estimator,
        DecisionTreeClassifier,
    )

    assert classifier.n_estimators == 200
    assert classifier.bootstrap is True
    assert classifier.bootstrap_features is False
    assert classifier.max_samples == 1.0
    assert classifier.max_features == 1.0
    assert classifier.random_state == RANDOM_STATE

    assert classifier.estimator.max_depth == 8
    assert classifier.estimator.min_samples_leaf == 20

    with pytest.raises(NotFittedError):
        model.predict_proba(
            np.zeros((2, len(FEATURE_COLUMNS)))
        )


@pytest.mark.parametrize(
    "parameter,invalid_value",
    [
        ("n_estimators", 0),
        ("n_estimators", -1),
        ("n_estimators", 1.5),
        ("n_estimators", True),
        ("max_depth", 0),
        ("max_depth", -2),
        ("max_depth", False),
        ("min_samples_leaf", 0),
        ("min_samples_leaf", -1),
        ("min_samples_leaf", True),
    ],
)
def test_bagging_rejects_invalid_parameters(
    parameter,
    invalid_value,
):
    with pytest.raises(ValueError, match=parameter):
        build_bagging_pipeline(
            **{parameter: invalid_value}
        )


def test_bagging_trains_and_evaluates():
    dataset = make_dataset()

    model, metrics = small_bagging(dataset)

    classifier = model.named_steps["classifier"]

    assert len(classifier.estimators_) == 10
    assert len(model.classes_) == 2

    assert metrics["samples"] == 10
    assert 0 <= metrics["average_precision"] <= 1
    assert 0 <= metrics["roc_auc"] <= 1

    assert sum(
        metrics[key] for key in ("tn", "fp", "fn", "tp")
    ) == 10


def test_bagging_bootstrap_sampling():
    dataset = make_dataset()

    model, _ = small_bagging(dataset)
    classifier = model.named_steps["classifier"]

    assert classifier.bootstrap is True
    assert classifier.bootstrap_features is False

    # Every estimator draws one full-size bootstrap sample
    # from the 40 training observations.
    assert len(classifier.estimators_samples_) == 10

    for sample_indices in classifier.estimators_samples_:
        assert len(sample_indices) == 40
        assert sample_indices.min() >= 0
        assert sample_indices.max() < 40

    # Fixed-seed sampling must actually produce repetitions.
    assert any(
        len(np.unique(indices)) < len(indices)
        for indices in classifier.estimators_samples_
    )


def test_bagging_uses_all_features():
    dataset = make_dataset()

    model, _ = small_bagging(dataset)
    classifier = model.named_steps["classifier"]

    expected = np.arange(len(FEATURE_COLUMNS))

    for feature_indices in classifier.estimators_features_:
        np.testing.assert_array_equal(
            feature_indices,
            expected,
        )


def test_bagging_excludes_embargo_and_test():
    dataset = make_dataset()

    model_a, metrics_a = small_bagging(dataset)

    modified = dataset.copy()
    excluded = modified["partition"].isin(
        ["embargo", "test"]
    )

    modified.loc[
        excluded,
        list(FEATURE_COLUMNS),
    ] = 999999.0

    modified.loc[
        excluded,
        "repeat_purchase_60d",
    ] = 1

    model_b, metrics_b = small_bagging(modified)

    assert metrics_a == metrics_b

    validation = dataset.loc[
        dataset["partition"].eq("validation"),
        list(FEATURE_COLUMNS),
    ]

    np.testing.assert_allclose(
        model_a.predict_proba(validation),
        model_b.predict_proba(validation),
    )


def test_bagging_is_reproducible():
    dataset = make_dataset()

    model_a, metrics_a = small_bagging(dataset)
    model_b, metrics_b = small_bagging(dataset)

    assert metrics_a == metrics_b

    validation = dataset.loc[
        dataset["partition"].eq("validation"),
        list(FEATURE_COLUMNS),
    ]

    np.testing.assert_allclose(
        model_a.predict_proba(validation),
        model_b.predict_proba(validation),
    )


def test_bagging_rejects_missing_features():
    dataset = make_dataset().drop(columns=["monetary"])

    with pytest.raises(
        ValueError,
        match="Missing dataset columns",
    ):
        small_bagging(dataset)


def test_bagging_rejects_date_overlap():
    dataset = make_dataset()

    dataset.loc[
        dataset["partition"].eq("validation"),
        "ObservationDate",
    ] = "2010-12-01"

    with pytest.raises(ValueError, match="overlap"):
        small_bagging(dataset)


def test_bagging_rejects_nonfinite_features():
    dataset = make_dataset()
    dataset.loc[0, "monetary"] = np.inf

    with pytest.raises(
        ValueError,
        match="non-finite",
    ):
        small_bagging(dataset)
