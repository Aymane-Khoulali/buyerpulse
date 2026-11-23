
"""Tests for BuyerPulse chronological Logistic Regression training."""

import numpy as np
import pandas as pd
import pytest

from src.model import FEATURE_COLUMNS
from src.train import train_logistic_regression


def make_dataset():
    """Create a small synthetic dataset with all four partitions."""
    rows = []

    partitions = [
        ("train", "2010-04-01", 12),
        ("embargo", "2011-02-01", 4),
        ("validation", "2011-04-01", 8),
        ("test", "2011-08-01", 4),
    ]

    customer_id = 1000

    for partition, date, count in partitions:
        for i in range(count):
            positive = i % 2

            row = {
                "Customer ID": customer_id,
                "ObservationDate": date,
                "recency_days": float(5 + i * 3),
                "frequency": i + 1,
                "monetary": float(100 + i * 25),
                "average_order_value": float(40 + i * 5),
                "avg_days_between_orders": float(i * 2),
                "purchase_frequency_30d": i % 4,
                "unique_products": i + 2,
                "repeat_purchase_60d": positive,
                "partition": partition,
            }

            rows.append(row)
            customer_id += 1

    return pd.DataFrame(rows)


def test_logistic_regression_trains_successfully():
    dataset = make_dataset()

    model, metrics = train_logistic_regression(dataset)

    assert list(model.named_steps) == [
        "scaler",
        "classifier",
    ]

    assert hasattr(model.named_steps["scaler"], "mean_")
    assert hasattr(
        model.named_steps["classifier"],
        "coef_",
    )

    assert metrics["samples"] == 8
    assert metrics["positives"] == 4
    assert metrics["negatives"] == 4

    assert 0 <= metrics["average_precision"] <= 1
    assert 0 <= metrics["roc_auc"] <= 1


def test_scaler_uses_training_statistics_only():
    dataset = make_dataset()

    model, _ = train_logistic_regression(dataset)

    train = dataset.loc[
        dataset["partition"] == "train",
        list(FEATURE_COLUMNS),
    ]

    np.testing.assert_allclose(
        model.named_steps["scaler"].mean_,
        train.mean().to_numpy(),
    )

    np.testing.assert_allclose(
        model.named_steps["scaler"].var_,
        train.var(ddof=0).to_numpy(),
    )


def test_embargo_and_test_do_not_affect_model():
    dataset = make_dataset()

    original_model, original_metrics = (
        train_logistic_regression(dataset)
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
        train_logistic_regression(modified)
    )

    np.testing.assert_allclose(
        original_model.named_steps["classifier"].coef_,
        modified_model.named_steps["classifier"].coef_,
    )

    np.testing.assert_allclose(
        original_model.named_steps["scaler"].mean_,
        modified_model.named_steps["scaler"].mean_,
    )

    assert original_metrics == modified_metrics


def test_missing_feature_column_rejected():
    dataset = make_dataset().drop(
        columns=["monetary"]
    )

    with pytest.raises(ValueError, match="Missing dataset columns"):
        train_logistic_regression(dataset)


def test_missing_training_feature_rejected():
    dataset = make_dataset()

    index = dataset.index[
        dataset["partition"] == "train"
    ][0]

    dataset.loc[index, "frequency"] = np.nan

    with pytest.raises(ValueError, match="non-finite"):
        train_logistic_regression(dataset)


def test_duplicate_training_snapshots_rejected():
    dataset = make_dataset()

    duplicate = dataset.loc[
        dataset["partition"] == "train"
    ].iloc[[0]]

    dataset = pd.concat(
        [dataset, duplicate],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="duplicate snapshot keys"):
        train_logistic_regression(dataset)


def test_nonbinary_target_rejected():
    dataset = make_dataset()

    index = dataset.index[
        dataset["partition"] == "validation"
    ][0]

    dataset.loc[
        index,
        "repeat_purchase_60d",
    ] = 2

    with pytest.raises(ValueError, match="binary targets"):
        train_logistic_regression(dataset)


def test_overlapping_train_validation_dates_rejected():
    dataset = make_dataset()

    dataset.loc[
        dataset["partition"] == "validation",
        "ObservationDate",
    ] = "2010-04-01"

    with pytest.raises(ValueError, match="overlap"):
        train_logistic_regression(dataset)


def test_empty_validation_partition_rejected():
    dataset = make_dataset()

    dataset = dataset.loc[
        dataset["partition"] != "validation"
    ].copy()

    with pytest.raises(ValueError, match="cannot be empty"):
        train_logistic_regression(dataset)


def test_single_class_training_target_rejected():
    dataset = make_dataset()

    dataset.loc[
        dataset["partition"] == "train",
        "repeat_purchase_60d",
    ] = 0

    with pytest.raises(ValueError, match="both target classes"):
        train_logistic_regression(dataset)
