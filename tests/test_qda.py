
"""Tests for BuyerPulse's Quadratic Discriminant Analysis model."""

import numpy as np
import pandas as pd
import pytest

from sklearn.discriminant_analysis import (
    QuadraticDiscriminantAnalysis,
)
from sklearn.exceptions import NotFittedError
from sklearn.preprocessing import StandardScaler

from src.model import FEATURE_COLUMNS
from src.qda_model import (
    build_qda_pipeline,
    train_qda,
)
from tests.test_random_forest import make_dataset


def validation_features(dataset):
    """Return validation features in model feature order."""
    return dataset.loc[
        dataset["partition"].eq("validation"),
        list(FEATURE_COLUMNS),
    ]


def test_qda_factory_is_unfitted():
    model = build_qda_pipeline()

    assert list(model.named_steps) == [
        "scaler",
        "classifier",
    ]

    assert isinstance(
        model.named_steps["scaler"],
        StandardScaler,
    )

    classifier = model.named_steps["classifier"]

    assert isinstance(
        classifier,
        QuadraticDiscriminantAnalysis,
    )

    assert classifier.reg_param == 0.1
    assert classifier.store_covariance is True

    with pytest.raises(NotFittedError):
        model.predict_proba(
            np.zeros((2, len(FEATURE_COLUMNS)))
        )


@pytest.mark.parametrize(
    "reg_param",
    [0.0, 0.1, 0.25, 0.5, 1.0],
)
def test_qda_accepts_valid_regularization(reg_param):
    model = build_qda_pipeline(
        reg_param=reg_param,
    )

    assert (
        model.named_steps["classifier"].reg_param
        == reg_param
    )


@pytest.mark.parametrize(
    "invalid",
    [
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        None,
        "invalid",
    ],
)
def test_qda_rejects_invalid_regularization(invalid):
    with pytest.raises(
        ValueError,
        match="reg_param",
    ):
        build_qda_pipeline(
            reg_param=invalid,
        )


def test_qda_trains_and_evaluates():
    dataset = make_dataset()

    model, metrics = train_qda(dataset)

    assert list(model.classes_) == [0, 1]
    assert metrics["samples"] == 10

    assert 0 <= metrics["average_precision"] <= 1
    assert 0 <= metrics["roc_auc"] <= 1
    assert 0 <= metrics["precision"] <= 1
    assert 0 <= metrics["recall"] <= 1
    assert 0 <= metrics["f1"] <= 1

    assert sum(
        metrics[key]
        for key in ("tn", "fp", "fn", "tp")
    ) == 10


def test_qda_covariance_matrices():
    dataset = make_dataset()

    model, _ = train_qda(dataset)
    classifier = model.named_steps["classifier"]

    assert len(classifier.covariance_) == 2

    for covariance in classifier.covariance_:
        assert covariance.shape == (
            len(FEATURE_COLUMNS),
            len(FEATURE_COLUMNS),
        )

        assert np.isfinite(covariance).all()

        np.testing.assert_allclose(
            covariance,
            covariance.T,
            atol=1e-8,
        )


def test_qda_probabilities_are_valid():
    dataset = make_dataset()

    model, _ = train_qda(dataset)

    probabilities = model.predict_proba(
        validation_features(dataset)
    )

    assert probabilities.shape == (10, 2)
    assert np.isfinite(probabilities).all()
    assert (probabilities >= 0).all()
    assert (probabilities <= 1).all()

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-8,
    )


def test_qda_scaler_uses_training_only():
    dataset = make_dataset()

    model, _ = train_qda(dataset)

    training = dataset.loc[
        dataset["partition"].eq("train"),
        list(FEATURE_COLUMNS),
    ]

    scaler = model.named_steps["scaler"]

    np.testing.assert_allclose(
        scaler.mean_,
        training.mean().to_numpy(),
    )

    np.testing.assert_allclose(
        scaler.var_,
        training.var(ddof=0).to_numpy(),
    )


def test_qda_excludes_embargo_and_test():
    dataset = make_dataset()

    model_a, metrics_a = train_qda(dataset)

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

    model_b, metrics_b = train_qda(modified)

    assert metrics_a == metrics_b

    np.testing.assert_allclose(
        model_a.predict_proba(
            validation_features(dataset)
        ),
        model_b.predict_proba(
            validation_features(dataset)
        ),
        atol=1e-8,
    )


def test_qda_is_reproducible():
    dataset = make_dataset()

    model_a, metrics_a = train_qda(dataset)
    model_b, metrics_b = train_qda(dataset)

    assert metrics_a == metrics_b

    np.testing.assert_allclose(
        model_a.predict_proba(
            validation_features(dataset)
        ),
        model_b.predict_proba(
            validation_features(dataset)
        ),
        atol=1e-8,
    )


def test_qda_supports_fixed_regularization():
    dataset = make_dataset()

    model, metrics = train_qda(
        dataset,
        reg_param=0.5,
    )

    assert (
        model.named_steps["classifier"].reg_param
        == 0.5
    )

    assert 0 <= metrics["average_precision"] <= 1


def test_qda_rejects_missing_features():
    dataset = make_dataset().drop(
        columns=["monetary"]
    )

    with pytest.raises(
        ValueError,
        match="Missing dataset columns",
    ):
        train_qda(dataset)


def test_qda_rejects_nonfinite_features():
    dataset = make_dataset()

    index = dataset.index[
        dataset["partition"].eq("train")
    ][0]

    dataset.loc[index, "monetary"] = np.inf

    with pytest.raises(
        ValueError,
        match="non-finite",
    ):
        train_qda(dataset)


def test_qda_rejects_invalid_targets():
    dataset = make_dataset()

    index = dataset.index[
        dataset["partition"].eq("train")
    ][0]

    dataset.loc[
        index,
        "repeat_purchase_60d",
    ] = 2

    with pytest.raises(
        ValueError,
        match="binary targets",
    ):
        train_qda(dataset)


def test_qda_rejects_date_overlap():
    dataset = make_dataset()

    dataset.loc[
        dataset["partition"].eq("validation"),
        "ObservationDate",
    ] = "2010-12-01"

    with pytest.raises(
        ValueError,
        match="overlap",
    ):
        train_qda(dataset)


def test_qda_does_not_modify_input():
    dataset = make_dataset()
    original = dataset.copy(deep=True)

    train_qda(dataset)

    pd.testing.assert_frame_equal(
        dataset,
        original,
    )
