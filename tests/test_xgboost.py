
"""Tests for BuyerPulse's XGBoost classifier."""

import numpy as np
import pytest

from sklearn.exceptions import NotFittedError
from xgboost import XGBClassifier

from src.model import FEATURE_COLUMNS, RANDOM_STATE
from src.xgboost_model import (
    build_xgboost_pipeline,
    train_xgboost,
)
from tests.test_random_forest import make_dataset


def small_xgboost(dataset):
    """Fit a small XGBoost model for fast synthetic tests."""
    return train_xgboost(
        dataset,
        n_estimators=10,
        max_depth=2,
        learning_rate=0.1,
        min_child_weight=1.0,
        subsample=1.0,
        colsample_bytree=1.0,
    )


def validation_features(dataset):
    """Extract the synthetic validation feature matrix."""
    return dataset.loc[
        dataset["partition"].eq("validation"),
        list(FEATURE_COLUMNS),
    ]


def test_xgboost_factory_is_unfitted():
    model = build_xgboost_pipeline()
    classifier = model.named_steps["classifier"]

    assert isinstance(classifier, XGBClassifier)
    assert classifier.n_estimators == 200
    assert classifier.max_depth == 4
    assert classifier.learning_rate == 0.05
    assert classifier.min_child_weight == 5.0
    assert classifier.subsample == 0.8
    assert classifier.colsample_bytree == 0.8
    assert classifier.reg_lambda == 1.0
    assert classifier.tree_method == "hist"
    assert classifier.objective == "binary:logistic"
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
        ("min_child_weight", 0),
        ("min_child_weight", -1),
        ("subsample", 0),
        ("subsample", 1.1),
        ("colsample_bytree", 0),
        ("colsample_bytree", 1.1),
    ],
)
def test_xgboost_rejects_invalid_parameters(
    parameter,
    invalid_value,
):
    with pytest.raises(ValueError, match=parameter):
        build_xgboost_pipeline(
            **{parameter: invalid_value}
        )


def test_xgboost_trains_and_evaluates():
    dataset = make_dataset()

    model, metrics = small_xgboost(dataset)
    classifier = model.named_steps["classifier"]

    assert len(model.classes_) == 2
    assert classifier.n_estimators == 10

    assert metrics["samples"] == 10
    assert 0 <= metrics["average_precision"] <= 1
    assert 0 <= metrics["roc_auc"] <= 1

    assert sum(
        metrics[name]
        for name in ("tn", "fp", "fn", "tp")
    ) == 10


def test_xgboost_probabilities_are_valid():
    dataset = make_dataset()

    model, _ = small_xgboost(dataset)

    scores = model.predict_proba(
        validation_features(dataset)
    )

    assert scores.shape == (10, 2)
    assert np.isfinite(scores).all()
    assert (scores >= 0).all()
    assert (scores <= 1).all()

    np.testing.assert_allclose(
        scores.sum(axis=1),
        1.0,
        atol=1e-6,
    )


def test_xgboost_excludes_embargo_and_test():
    dataset = make_dataset()

    model_a, metrics_a = small_xgboost(dataset)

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

    model_b, metrics_b = small_xgboost(modified)

    assert metrics_a == metrics_b

    np.testing.assert_allclose(
        model_a.predict_proba(
            validation_features(dataset)
        ),
        model_b.predict_proba(
            validation_features(dataset)
        ),
        atol=1e-6,
    )


def test_xgboost_is_reproducible():
    dataset = make_dataset()

    model_a, metrics_a = small_xgboost(dataset)
    model_b, metrics_b = small_xgboost(dataset)

    assert metrics_a == metrics_b

    np.testing.assert_allclose(
        model_a.predict_proba(
            validation_features(dataset)
        ),
        model_b.predict_proba(
            validation_features(dataset)
        ),
        atol=1e-6,
    )


def test_xgboost_exposes_feature_importances():
    dataset = make_dataset()

    model, _ = small_xgboost(dataset)

    importances = (
        model.named_steps["classifier"]
        .feature_importances_
    )

    assert len(importances) == len(FEATURE_COLUMNS)
    assert np.isfinite(importances).all()
    assert (importances >= 0).all()


def test_xgboost_rejects_missing_features():
    dataset = make_dataset().drop(
        columns=["monetary"]
    )

    with pytest.raises(
        ValueError,
        match="Missing dataset columns",
    ):
        small_xgboost(dataset)


def test_xgboost_rejects_date_overlap():
    dataset = make_dataset()

    dataset.loc[
        dataset["partition"].eq("validation"),
        "ObservationDate",
    ] = "2010-12-01"

    with pytest.raises(ValueError, match="overlap"):
        small_xgboost(dataset)


def test_xgboost_rejects_nonfinite_features():
    dataset = make_dataset()

    dataset.loc[0, "monetary"] = np.inf

    with pytest.raises(
        ValueError,
        match="non-finite",
    ):
        small_xgboost(dataset)


def test_xgboost_rejects_nonbinary_targets():
    dataset = make_dataset()

    dataset.loc[0, "repeat_purchase_60d"] = 2

    with pytest.raises(
        ValueError,
        match="binary targets",
    ):
        small_xgboost(dataset)
