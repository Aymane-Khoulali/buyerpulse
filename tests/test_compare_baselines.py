
"""Tests for BuyerPulse's official baseline comparison runner."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from scripts.compare_baselines import compare_baselines
from tests.test_train import make_dataset


def test_compare_baselines_trains_all_three_models():
    dataset = make_dataset()

    result = compare_baselines(dataset)

    assert len(result) == 3

    assert set(result["model"]) == {
        "logistic_regression",
        "knn",
        "decision_tree",
    }

    assert (result["samples"] == 8).all()

    assert result["average_precision"].between(0, 1).all()


def test_comparison_ranks_by_average_precision():
    dataset = make_dataset()

    result = compare_baselines(dataset)

    assert result["average_precision"].is_monotonic_decreasing


def test_comparison_is_reproducible():
    dataset = make_dataset()

    first = compare_baselines(dataset)
    second = compare_baselines(dataset)

    pd.testing.assert_frame_equal(first, second)


def test_comparison_excludes_embargo_and_test():
    dataset = make_dataset()

    original = compare_baselines(dataset)

    modified = dataset.copy()
    excluded = modified["partition"].isin(["embargo", "test"])

    feature_columns = [
        "recency_days",
        "frequency",
        "monetary",
        "average_order_value",
        "avg_days_between_orders",
        "purchase_frequency_30d",
        "unique_products",
    ]

    modified.loc[excluded, feature_columns] = 999999.0
    modified.loc[excluded, "repeat_purchase_60d"] = 1

    updated = compare_baselines(modified)

    pd.testing.assert_frame_equal(original, updated)


def test_comparison_rejects_missing_partition():
    dataset = make_dataset().drop(columns=["partition"])

    with pytest.raises(ValueError, match="Missing partition"):
        compare_baselines(dataset)


def test_comparison_rejects_missing_validation():
    dataset = make_dataset()
    dataset = dataset.loc[
        dataset["partition"] != "validation"
    ]

    with pytest.raises(ValueError, match="cannot be empty"):
        compare_baselines(dataset)


def test_comparison_rejects_duplicate_validation_keys():
    dataset = make_dataset()

    duplicate = dataset.loc[
        dataset["partition"] == "validation"
    ].iloc[[0]]

    dataset = pd.concat([dataset, duplicate], ignore_index=True)

    with pytest.raises(ValueError, match="duplicate snapshot keys"):
        compare_baselines(dataset)


def test_comparison_uses_shared_validation_frame():
    dataset = make_dataset()

    with patch(
        "scripts.compare_baselines.compare_classifiers",
        wraps=__import__(
            "src.evaluate", fromlist=["compare_classifiers"]
        ).compare_classifiers,
    ) as comparison_mock:
        result = compare_baselines(dataset)

    comparison_mock.assert_called_once()

    passed_frame = comparison_mock.call_args.kwargs[
        "validation_frame"
    ]

    assert passed_frame["partition"].eq("validation").all()
    assert len(passed_frame) == 8
    assert len(result) == 3

    for model_name in [
        "logistic_regression",
        "knn",
        "decision_tree",
    ]:
        assert model_name in passed_frame.columns
        assert np.isfinite(passed_frame[model_name]).all()
        assert passed_frame[model_name].between(0, 1).all()
