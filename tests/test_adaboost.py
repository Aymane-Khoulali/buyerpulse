
"""Tests for BuyerPulse's AdaBoost classifier."""

import numpy as np
import pytest

from sklearn.ensemble import AdaBoostClassifier
from sklearn.exceptions import NotFittedError
from sklearn.tree import DecisionTreeClassifier

from src.adaboost import (
    build_adaboost_pipeline,
    train_adaboost,
)
from src.model import FEATURE_COLUMNS, RANDOM_STATE
from tests.test_random_forest import make_dataset


def small_adaboost(dataset):
    """Fit a small ensemble for fast synthetic tests."""
    return train_adaboost(
        dataset,
        n_estimators=10,
        learning_rate=0.5,
        max_depth=1,
    )


def test_adaboost_factory_is_unfitted():
    model = build_adaboost_pipeline()
    classifier = model.named_steps["classifier"]

    assert isinstance(classifier, AdaBoostClassifier)
    assert isinstance(
        classifier.estimator,
        DecisionTreeClassifier,
    )
    assert classifier.n_estimators == 200
    assert classifier.learning_rate == 0.1
    assert classifier.estimator.max_depth == 1
    assert classifier.random_state == RANDOM_STATE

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
        ("learning_rate", 0),
        ("learning_rate", -0.1),
        ("learning_rate", float("nan")),
        ("learning_rate", float("inf")),
        ("learning_rate", True),
    ],
)
def test_adaboost_rejects_invalid_parameters(
    parameter,
    invalid_value,
):
    with pytest.raises(ValueError, match=parameter):
        build_adaboost_pipeline(
            **{parameter: invalid_value}
        )


def test_adaboost_trains_and_evaluates():
    dataset = make_dataset()

    model, metrics = small_adaboost(dataset)
    classifier = model.named_steps["classifier"]

    assert len(classifier.estimators_) >= 1
    assert len(classifier.estimators_) <= 10
    assert len(model.classes_) == 2

    assert metrics["samples"] == 10
    assert 0 <= metrics["average_precision"] <= 1
    assert 0 <= metrics["roc_auc"] <= 1

    assert sum(
        metrics[key] for key in ("tn", "fp", "fn", "tp")
    ) == 10


def test_adaboost_uses_decision_tree_weak_learners():
    dataset = make_dataset()

    model, _ = small_adaboost(dataset)
    classifier = model.named_steps["classifier"]

    assert len(classifier.estimators_) > 0

    for estimator in classifier.estimators_:
        assert isinstance(
            estimator,
            DecisionTreeClassifier,
        )
        assert estimator.max_depth == 1


def test_adaboost_excludes_embargo_and_test():
    dataset = make_dataset()

    model_a, metrics_a = small_adaboost(dataset)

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

    model_b, metrics_b = small_adaboost(modified)

    assert metrics_a == metrics_b

    validation = dataset.loc[
        dataset["partition"].eq("validation"),
        list(FEATURE_COLUMNS),
    ]

    np.testing.assert_allclose(
        model_a.predict_proba(validation),
        model_b.predict_proba(validation),
    )


def test_adaboost_is_reproducible():
    dataset = make_dataset()

    model_a, metrics_a = small_adaboost(dataset)
    model_b, metrics_b = small_adaboost(dataset)

    assert metrics_a == metrics_b

    validation = dataset.loc[
        dataset["partition"].eq("validation"),
        list(FEATURE_COLUMNS),
    ]

    np.testing.assert_allclose(
        model_a.predict_proba(validation),
        model_b.predict_proba(validation),
    )


def test_adaboost_probabilities_are_valid():
    dataset = make_dataset()

    model, _ = small_adaboost(dataset)

    validation = dataset.loc[
        dataset["partition"].eq("validation"),
        list(FEATURE_COLUMNS),
    ]

    scores = model.predict_proba(validation)

    assert scores.shape == (10, 2)
    assert np.isfinite(scores).all()
    assert (scores >= 0).all()
    assert (scores <= 1).all()

    np.testing.assert_allclose(
        scores.sum(axis=1),
        1.0,
    )


def test_adaboost_rejects_missing_features():
    dataset = make_dataset().drop(columns=["monetary"])

    with pytest.raises(
        ValueError,
        match="Missing dataset columns",
    ):
        small_adaboost(dataset)


def test_adaboost_rejects_date_overlap():
    dataset = make_dataset()

    dataset.loc[
        dataset["partition"].eq("validation"),
        "ObservationDate",
    ] = "2010-12-01"

    with pytest.raises(ValueError, match="overlap"):
        small_adaboost(dataset)


def test_adaboost_rejects_nonfinite_features():
    dataset = make_dataset()
    dataset.loc[0, "monetary"] = np.inf

    with pytest.raises(
        ValueError,
        match="non-finite",
    ):
        small_adaboost(dataset)
