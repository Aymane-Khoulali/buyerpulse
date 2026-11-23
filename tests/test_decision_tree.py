
"""Tests for BuyerPulse Decision Tree baseline training."""

import numpy as np
import pytest

from src.model import (
    FEATURE_COLUMNS,
    build_decision_tree_pipeline,
)
from src.train import train_decision_tree
from tests.test_train import make_dataset


def test_tree_factory_is_unfitted():
    model = build_decision_tree_pipeline()

    assert list(model.named_steps) == ["classifier"]

    tree = model.named_steps["classifier"]

    assert tree.max_depth == 5
    assert tree.min_samples_leaf == 20
    assert tree.random_state == 42
    assert not hasattr(tree, "tree_")


@pytest.mark.parametrize(
    "invalid_depth",
    [0, -1, True, 2.5, "five"],
)
def test_tree_rejects_invalid_depth(invalid_depth):
    with pytest.raises(ValueError, match="max_depth"):
        build_decision_tree_pipeline(
            max_depth=invalid_depth
        )


@pytest.mark.parametrize(
    "invalid_leaf",
    [0, -1, True, 2.5, "twenty"],
)
def test_tree_rejects_invalid_min_samples_leaf(invalid_leaf):
    with pytest.raises(ValueError, match="min_samples_leaf"):
        build_decision_tree_pipeline(
            min_samples_leaf=invalid_leaf
        )


def test_tree_trains_and_evaluates():
    dataset = make_dataset()

    model, metrics = train_decision_tree(dataset)

    tree = model.named_steps["classifier"]

    assert hasattr(tree, "tree_")
    assert tree.get_depth() <= 5

    assert metrics["samples"] == 8
    assert metrics["positives"] == 4
    assert metrics["negatives"] == 4
    assert 0 <= metrics["average_precision"] <= 1


def test_tree_excludes_embargo_and_test():
    dataset = make_dataset()

    original_model, original_metrics = (
        train_decision_tree(dataset)
    )

    modified = dataset.copy()

    excluded = modified["partition"].isin([
        "embargo",
        "test",
    ])

    modified.loc[
        excluded,
        list(FEATURE_COLUMNS),
    ] = 999999.0

    modified.loc[
        excluded,
        "repeat_purchase_60d",
    ] = 1

    modified_model, modified_metrics = (
        train_decision_tree(modified)
    )

    np.testing.assert_allclose(
        original_model.named_steps[
            "classifier"
        ].feature_importances_,
        modified_model.named_steps[
            "classifier"
        ].feature_importances_,
    )

    assert original_metrics == modified_metrics


def test_tree_rejects_missing_feature():
    dataset = make_dataset().drop(
        columns=["monetary"]
    )

    with pytest.raises(ValueError, match="Missing dataset columns"):
        train_decision_tree(dataset)


def test_tree_rejects_overlapping_dates():
    dataset = make_dataset()

    dataset.loc[
        dataset["partition"] == "validation",
        "ObservationDate",
    ] = "2010-04-01"

    with pytest.raises(ValueError, match="overlap"):
        train_decision_tree(dataset)


def test_tree_rejects_nonbinary_target():
    dataset = make_dataset()

    index = dataset.index[
        dataset["partition"] == "train"
    ][0]

    dataset.loc[index, "repeat_purchase_60d"] = 2

    with pytest.raises(ValueError, match="binary targets"):
        train_decision_tree(dataset)


def test_tree_rejects_nonfinite_feature():
    dataset = make_dataset()

    index = dataset.index[
        dataset["partition"] == "validation"
    ][0]

    dataset.loc[index, "recency_days"] = np.inf

    with pytest.raises(ValueError, match="non-finite"):
        train_decision_tree(dataset)
