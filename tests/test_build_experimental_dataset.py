"""Tests for BuyerPulse's separate experimental dataset builder."""

import hashlib

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from scripts import build_experimental_dataset as builder
from src.experimental_features import EXPERIMENTAL_FEATURE_COLUMNS
from src.training_dataset import (
    FEATURE_COLUMNS,
    KEY_COLUMNS,
    PARTITION_KEY,
    TARGET_KEY,
)


def make_development():
    """Small synthetic dataset preserving the original schema."""
    return pd.DataFrame({
        "Customer ID": [1, 2, 3, 4],
        "ObservationDate": pd.to_datetime([
            "2011-01-01",
            "2011-01-01",
            "2011-04-01",
            "2011-04-01",
        ]),
        "recency_days": [10.0, 20.0, 30.0, 40.0],
        "frequency": [2, 3, 4, 5],
        "monetary": [100.0, 200.0, 300.0, 400.0],
        "average_order_value": [50.0, 200/3, 75.0, 80.0],
        "avg_days_between_orders": [5.0, 8.0, 10.0, 12.0],
        "purchase_frequency_30d": [1, 1, 0, 0],
        "unique_products": [2, 3, 4, 5],
        TARGET_KEY: [1, 0, 1, 0],
        PARTITION_KEY: [
            "train",
            "train",
            "validation",
            "validation",
        ],
    })


def make_additional():
    return pd.DataFrame({
        "Customer ID": [1, 2, 3, 4],
        "ObservationDate": pd.to_datetime([
            "2011-01-01",
            "2011-01-01",
            "2011-04-01",
            "2011-04-01",
        ]),
        "std_days_between_orders": [0.0, 5.0, 10.0, 15.0],
        "monetary_90d": [50.0, 100.0, 0.0, 200.0],
        "customer_tenure_days": [30.0, 60.0, 90.0, 120.0],
    })


@pytest.fixture
def small_expected_counts(monkeypatch):
    monkeypatch.setattr(builder, "EXPECTED_TOTAL", 4)
    monkeypatch.setattr(
        builder,
        "EXPECTED_PARTITIONS",
        {"train": 2, "validation": 2},
    )


def test_experimental_schema(small_expected_counts):
    result = builder.assemble_experimental_dataset(
        make_development(),
        make_additional(),
    )

    assert result.columns.tolist() == builder.EXPERIMENTAL_COLUMNS
    assert len(result) == 4
    assert len(FEATURE_COLUMNS + EXPERIMENTAL_FEATURE_COLUMNS) == 10


def test_preserves_all_original_columns(small_expected_counts):
    original = make_development()

    result = builder.assemble_experimental_dataset(
        original,
        make_additional(),
    )

    assert_frame_equal(
        original.reset_index(drop=True),
        result[original.columns].reset_index(drop=True),
        check_exact=True,
    )


def test_preserves_original_inputs(small_expected_counts):
    development = make_development()
    additional = make_additional()

    before_development = development.copy(deep=True)
    before_additional = additional.copy(deep=True)

    builder.assemble_experimental_dataset(
        development,
        additional,
    )

    assert_frame_equal(development, before_development)
    assert_frame_equal(additional, before_additional)


def test_feature_values_are_correct(small_expected_counts):
    result = builder.assemble_experimental_dataset(
        make_development(),
        make_additional(),
    )

    assert result["monetary_90d"].tolist() == [
        50.0, 100.0, 0.0, 200.0
    ]

    assert result["customer_tenure_days"].tolist() == [
        30.0, 60.0, 90.0, 120.0
    ]


def test_rejects_missing_experimental_snapshot(small_expected_counts):
    additional = make_additional().iloc[:-1].copy()

    with pytest.raises(ValueError, match="no experimental features"):
        builder.assemble_experimental_dataset(
            make_development(),
            additional,
        )


def test_rejects_duplicate_development_keys(small_expected_counts):
    development = make_development()
    development.loc[1, KEY_COLUMNS] = development.loc[
        0, KEY_COLUMNS
    ].to_numpy()

    with pytest.raises(ValueError, match="Duplicate development"):
        builder.assemble_experimental_dataset(
            development,
            make_additional(),
        )


def test_rejects_duplicate_experimental_keys(small_expected_counts):
    additional = make_additional()
    additional.loc[1, KEY_COLUMNS] = additional.loc[
        0, KEY_COLUMNS
    ].to_numpy()

    with pytest.raises(ValueError, match="Duplicate experimental"):
        builder.assemble_experimental_dataset(
            make_development(),
            additional,
        )


@pytest.mark.parametrize("feature", EXPERIMENTAL_FEATURE_COLUMNS)
def test_rejects_missing_experimental_values(
    small_expected_counts, feature
):
    additional = make_additional()
    additional.loc[0, feature] = np.nan

    with pytest.raises(ValueError, match="Non-finite"):
        builder.assemble_experimental_dataset(
            make_development(),
            additional,
        )


@pytest.mark.parametrize("feature", EXPERIMENTAL_FEATURE_COLUMNS)
def test_rejects_negative_experimental_values(
    small_expected_counts, feature
):
    additional = make_additional()
    additional.loc[0, feature] = -1.0

    with pytest.raises(ValueError, match="nonnegative"):
        builder.assemble_experimental_dataset(
            make_development(),
            additional,
        )


def test_rejects_forbidden_partition(small_expected_counts):
    development = make_development()
    development.loc[0, PARTITION_KEY] = "test"

    with pytest.raises(ValueError, match="forbidden partition"):
        builder.assemble_experimental_dataset(
            development,
            make_additional(),
        )


def test_rejects_incorrect_partition_counts(small_expected_counts):
    development = make_development()
    development.loc[0, PARTITION_KEY] = "validation"

    with pytest.raises(ValueError, match="partition size"):
        builder.assemble_experimental_dataset(
            development,
            make_additional(),
        )


def test_rejects_missing_target(small_expected_counts):
    development = make_development()
    development.loc[0, TARGET_KEY] = np.nan

    with pytest.raises(ValueError, match="Missing original target"):
        builder.assemble_experimental_dataset(
            development,
            make_additional(),
        )


def test_sha256_matches_independent_hash(tmp_path):
    path = tmp_path / "example.csv"
    path.write_bytes(b"BuyerPulse experimental integrity test\n")

    expected = hashlib.sha256(path.read_bytes()).hexdigest()

    assert builder.sha256(path) == expected


def test_actual_experimental_dataset_integrity():
    path = builder.EXPERIMENTAL_DATASET

    assert path.is_file()
    assert builder.sha256(path) == (
        "4d029b0f55da47e58fad5ce6b7274b3"
        "f688a571ecd0aa3c6dbb34a6f27d46d81"
    )

    data = pd.read_csv(path)

    assert len(data) == 42411
    assert len(data.columns) == 14
    assert set(data[PARTITION_KEY]) == {"train", "validation"}
    assert data[PARTITION_KEY].value_counts()["train"] == 32873
    assert data[PARTITION_KEY].value_counts()["validation"] == 9538
    assert not data.duplicated(KEY_COLUMNS).any()


def test_original_dataset_integrity():
    assert builder.sha256(builder.ORIGINAL_DATASET) == (
        builder.EXPECTED_ORIGINAL_SHA256
    )
