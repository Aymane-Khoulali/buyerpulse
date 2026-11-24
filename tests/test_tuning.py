
"""Tests for controlled chronological BuyerPulse model tuning."""

import numpy as np
import pandas as pd
import pytest

from src.tuning import (
    TUNING_GRID,
    run_tuning,
    select_best_per_model,
)
from tests.test_train import make_dataset


def make_tuning_dataset():
    """Build synthetic data with enough training rows for KNN k=31."""
    dataset = make_dataset()

    train = dataset.loc[
        dataset["partition"].eq("train")
    ].copy()

    copies = [dataset]

    for repetition in (1, 2):
        extra = train.copy()

        # Preserve synthetic features and labels while
        # assigning unique customer identifiers.
        extra["Customer ID"] += repetition * 10000

        copies.append(extra)

    return pd.concat(copies, ignore_index=True)


def test_tuning_grid_contains_expected_candidates():
    assert len(TUNING_GRID["logistic_regression"]) == 3
    assert len(TUNING_GRID["knn"]) == 6
    assert len(TUNING_GRID["decision_tree"]) == 6

    assert sum(
        len(configurations)
        for configurations in TUNING_GRID.values()
    ) == 15


def test_tuning_evaluates_all_fifteen_candidates():
    dataset = make_tuning_dataset()

    results = run_tuning(dataset)

    assert len(results) == 15

    assert set(results["model"]) == {
        "logistic_regression",
        "knn",
        "decision_tree",
    }

    assert (results["samples"] == 8).all()

    assert results["average_precision"].between(0, 1).all()

    assert results["average_precision"].is_monotonic_decreasing


def test_tuning_returns_only_aggregate_results():
    dataset = make_tuning_dataset()

    results = run_tuning(dataset)

    forbidden_columns = {
        "Customer ID",
        "ObservationDate",
        "repeat_purchase_60d",
        "partition",
    }

    assert forbidden_columns.isdisjoint(results.columns)

    assert not results.isna().any().any()


def test_tuning_excludes_embargo_and_test(monkeypatch):
    """Excluded partitions must not affect tuning metrics."""
    import src.tuning as tuning

    # Use one fixed candidate per model for this isolation test.
    monkeypatch.setattr(
        tuning,
        "TUNING_GRID",
        {
            name: [configurations[0]]
            for name, configurations in TUNING_GRID.items()
        },
    )

    dataset = make_tuning_dataset()

    original = run_tuning(dataset)

    modified = dataset.copy()

    excluded = modified["partition"].isin([
        "embargo",
        "test",
    ])

    feature_columns = [
        "recency_days",
        "frequency",
        "monetary",
        "average_order_value",
        "avg_days_between_orders",
        "purchase_frequency_30d",
        "unique_products",
    ]

    modified.loc[
        excluded,
        feature_columns,
    ] = 999999.0

    modified.loc[
        excluded,
        "repeat_purchase_60d",
    ] = 1

    updated = run_tuning(modified)

    pd.testing.assert_frame_equal(original, updated)


def test_tuning_is_reproducible(monkeypatch):
    import src.tuning as tuning

    monkeypatch.setattr(
        tuning,
        "TUNING_GRID",
        {
            name: [configurations[0]]
            for name, configurations in TUNING_GRID.items()
        },
    )

    dataset = make_tuning_dataset()

    first = run_tuning(dataset)
    second = run_tuning(dataset)

    pd.testing.assert_frame_equal(first, second)


def test_tuning_rejects_missing_feature():
    dataset = make_tuning_dataset()

    dataset = dataset.drop(columns=["monetary"])

    with pytest.raises(ValueError, match="Missing dataset columns"):
        run_tuning(dataset)


def test_tuning_rejects_overlapping_dates():
    dataset = make_tuning_dataset()

    dataset.loc[
        dataset["partition"] == "validation",
        "ObservationDate",
    ] = "2010-04-01"

    with pytest.raises(ValueError, match="overlap"):
        run_tuning(dataset)


def test_select_best_per_model():
    dataset = make_tuning_dataset()

    results = run_tuning(dataset)
    best = select_best_per_model(results)

    assert len(best) == 3

    assert best["model"].is_unique

    assert best["average_precision"].is_monotonic_decreasing

    for model_name in best["model"]:
        selected_ap = best.loc[
            best["model"].eq(model_name),
            "average_precision",
        ].iloc[0]

        expected_ap = results.loc[
            results["model"].eq(model_name),
            "average_precision",
        ].max()

        assert np.isclose(selected_ap, expected_ap)


def test_select_best_rejects_empty_results():
    with pytest.raises(ValueError, match="cannot be empty"):
        select_best_per_model(
            pd.DataFrame(
                columns=[
                    "model",
                    "average_precision",
                    "roc_auc",
                ]
            )
        )
