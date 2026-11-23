
"""Tests for BuyerPulse KNN baseline training."""

import numpy as np
import pandas as pd
import pytest

from src.model import FEATURE_COLUMNS, build_knn_pipeline
from src.train import train_knn
from tests.test_train import make_dataset


def test_knn_factory_is_unfitted():
    model = build_knn_pipeline()

    assert list(model.named_steps) == [
        "scaler",
        "classifier",
    ]
    assert model.named_steps["classifier"].n_neighbors == 5
    assert not hasattr(model.named_steps["scaler"], "mean_")


@pytest.mark.parametrize("invalid_k", [0, -1, True, 2.5, "five"])
def test_knn_factory_rejects_invalid_neighbors(invalid_k):
    with pytest.raises(ValueError, match="positive integer"):
        build_knn_pipeline(n_neighbors=invalid_k)


def test_knn_trains_and_evaluates():
    dataset = make_dataset()

    model, metrics = train_knn(dataset)

    assert hasattr(model.named_steps["scaler"], "mean_")
    assert hasattr(model.named_steps["classifier"], "classes_")
    assert metrics["samples"] == 8
    assert metrics["positives"] == 4
    assert metrics["negatives"] == 4
    assert 0 <= metrics["average_precision"] <= 1


def test_knn_scaler_uses_training_statistics_only():
    dataset = make_dataset()

    model, _ = train_knn(dataset)

    train = dataset.loc[
        dataset["partition"] == "train",
        list(FEATURE_COLUMNS),
    ]

    np.testing.assert_allclose(
        model.named_steps["scaler"].mean_,
        train.mean().to_numpy(),
    )


def test_knn_excludes_embargo_and_test():
    dataset = make_dataset()

    original_model, original_metrics = train_knn(dataset)

    modified = dataset.copy()
    excluded = modified["partition"].isin(["embargo", "test"])

    modified.loc[excluded, list(FEATURE_COLUMNS)] = 999999.0
    modified.loc[excluded, "repeat_purchase_60d"] = 1

    modified_model, modified_metrics = train_knn(modified)

    np.testing.assert_allclose(
        original_model.named_steps["scaler"].mean_,
        modified_model.named_steps["scaler"].mean_,
    )

    assert original_metrics == modified_metrics


def test_knn_rejects_missing_feature():
    dataset = make_dataset().drop(columns=["frequency"])

    with pytest.raises(ValueError, match="Missing dataset columns"):
        train_knn(dataset)


def test_knn_rejects_overlapping_dates():
    dataset = make_dataset()

    dataset.loc[
        dataset["partition"] == "validation",
        "ObservationDate",
    ] = "2010-04-01"

    with pytest.raises(ValueError, match="overlap"):
        train_knn(dataset)


def test_knn_rejects_nonbinary_targets():
    dataset = make_dataset()

    index = dataset.index[
        dataset["partition"] == "train"
    ][0]

    dataset.loc[index, "repeat_purchase_60d"] = 2

    with pytest.raises(ValueError, match="binary targets"):
        train_knn(dataset)
