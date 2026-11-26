
"""Tests for BuyerPulse's Linear Discriminant Analysis model."""

import numpy as np
import pytest

from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
)
from sklearn.exceptions import NotFittedError
from sklearn.preprocessing import StandardScaler

from src.lda_model import (
    build_lda_pipeline,
    train_lda,
)
from src.model import FEATURE_COLUMNS
from tests.test_random_forest import make_dataset


def validation_features(dataset):
    """Return validation features in the expected order."""
    return dataset.loc[
        dataset["partition"].eq("validation"),
        list(FEATURE_COLUMNS),
    ]


def test_lda_factory_is_unfitted():
    model = build_lda_pipeline()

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
        LinearDiscriminantAnalysis,
    )

    assert classifier.solver == "lsqr"
    assert classifier.shrinkage == "auto"

    with pytest.raises(NotFittedError):
        model.predict_proba(
            np.zeros((2, len(FEATURE_COLUMNS)))
        )


@pytest.mark.parametrize(
    "shrinkage",
    [
        "auto",
        0.0,
        0.25,
        0.5,
        1.0,
    ],
)
def test_lda_accepts_valid_shrinkage(shrinkage):
    model = build_lda_pipeline(
        shrinkage=shrinkage,
    )

    assert (
        model.named_steps["classifier"].shrinkage
        == shrinkage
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
def test_lda_rejects_invalid_shrinkage(invalid):
    with pytest.raises(
        ValueError,
        match="shrinkage",
    ):
        build_lda_pipeline(
            shrinkage=invalid,
        )


def test_lda_trains_and_evaluates():
    dataset = make_dataset()

    model, metrics = train_lda(dataset)

    assert list(model.classes_) == [0, 1]

    assert hasattr(
        model.named_steps["scaler"],
        "mean_",
    )

    assert hasattr(
        model.named_steps["classifier"],
        "coef_",
    )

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


def test_lda_probabilities_are_valid():
    dataset = make_dataset()

    model, _ = train_lda(dataset)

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


def test_lda_scaler_uses_training_only():
    dataset = make_dataset()

    model, _ = train_lda(dataset)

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


def test_lda_excludes_embargo_and_test():
    dataset = make_dataset()

    model_a, metrics_a = train_lda(dataset)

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

    model_b, metrics_b = train_lda(modified)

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


def test_lda_is_reproducible():
    dataset = make_dataset()

    model_a, metrics_a = train_lda(dataset)
    model_b, metrics_b = train_lda(dataset)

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


def test_lda_supports_fixed_shrinkage():
    dataset = make_dataset()

    model, metrics = train_lda(
        dataset,
        shrinkage=0.5,
    )

    assert (
        model.named_steps["classifier"].shrinkage
        == 0.5
    )

    assert 0 <= metrics["average_precision"] <= 1


def test_lda_rejects_missing_features():
    dataset = make_dataset().drop(
        columns=["monetary"]
    )

    with pytest.raises(
        ValueError,
        match="Missing dataset columns",
    ):
        train_lda(dataset)


def test_lda_rejects_nonfinite_features():
    dataset = make_dataset()

    index = dataset.index[
        dataset["partition"].eq("train")
    ][0]

    dataset.loc[index, "monetary"] = np.inf

    with pytest.raises(
        ValueError,
        match="non-finite",
    ):
        train_lda(dataset)


def test_lda_rejects_invalid_targets():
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
        train_lda(dataset)


def test_lda_rejects_date_overlap():
    dataset = make_dataset()

    dataset.loc[
        dataset["partition"].eq("validation"),
        "ObservationDate",
    ] = "2010-12-01"

    with pytest.raises(
        ValueError,
        match="overlap",
    ):
        train_lda(dataset)


def test_lda_does_not_modify_input():
    dataset = make_dataset()
    original = dataset.copy(deep=True)

    train_lda(dataset)

    import pandas as pd

    pd.testing.assert_frame_equal(
        dataset,
        original,
    )
