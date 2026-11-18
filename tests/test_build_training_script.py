
"""Tests for the reproducible BuyerPulse dataset export script."""

import hashlib
from pathlib import Path

import pandas as pd
import pytest

from scripts import build_training_dataset as builder
from src.training_dataset import TRAINING_COLUMNS


@pytest.fixture
def protected_directory(tmp_path, monkeypatch):
    """Use a temporary directory instead of real processed data."""
    processed = tmp_path / "processed"
    processed.mkdir()

    monkeypatch.setattr(
        builder,
        "PROCESSED_DIRECTORY",
        processed.resolve(),
    )

    return processed


@pytest.fixture
def sample_training():
    """Small synthetic training table; no actual customer records."""
    return pd.DataFrame({
        "Customer ID": [1001, 1002],
        "ObservationDate": pd.to_datetime([
            "2010-04-01",
            "2011-08-01",
        ]),
        "recency_days": [5.0, 12.0],
        "frequency": [3, 2],
        "monetary": [120.0, 80.0],
        "average_order_value": [40.0, 40.0],
        "avg_days_between_orders": [4.0, 10.0],
        "purchase_frequency_30d": [2, 1],
        "unique_products": [6, 4],
        "repeat_purchase_60d": [1, 0],
        "partition": ["train", "test"],
    })[TRAINING_COLUMNS]


def test_output_inside_processed_directory_is_accepted(
    protected_directory,
):
    output = protected_directory / "training.csv"

    result = builder.validate_output_location(output)

    assert result == output.resolve()


def test_output_outside_processed_directory_is_rejected(
    protected_directory,
    tmp_path,
):
    output = tmp_path / "outside.csv"

    with pytest.raises(ValueError, match="inside data/processed"):
        builder.validate_output_location(output)


def test_output_requires_csv_extension(protected_directory):
    output = protected_directory / "training.xlsx"

    with pytest.raises(ValueError, match="must end in .csv"):
        builder.validate_output_location(output)


def test_nested_processed_output_is_accepted(
    protected_directory,
):
    output = protected_directory / "experiments" / "training.csv"

    result = builder.validate_output_location(output)

    assert result == output.resolve()


def test_csv_export_preserves_schema_and_values(
    protected_directory,
    sample_training,
):
    output = protected_directory / "training.csv"

    builder.save_training_csv(sample_training, output)

    exported = pd.read_csv(
        output,
        parse_dates=["ObservationDate"],
    )

    assert exported.columns.tolist() == TRAINING_COLUMNS
    assert len(exported) == 2
    assert exported["repeat_purchase_60d"].tolist() == [1, 0]
    assert exported["partition"].tolist() == ["train", "test"]

    assert exported["monetary"].tolist() == pytest.approx(
        [120.0, 80.0]
    )


def test_export_returns_correct_sha256(
    protected_directory,
    sample_training,
):
    output = protected_directory / "training.csv"

    reported_hash = builder.save_training_csv(
        sample_training,
        output,
    )

    actual_hash = hashlib.sha256(
        output.read_bytes()
    ).hexdigest()

    assert reported_hash == actual_hash
    assert len(reported_hash) == 64


def test_existing_output_cannot_be_overwritten_by_default(
    protected_directory,
    sample_training,
):
    output = protected_directory / "training.csv"

    output.write_text("existing important dataset\n")
    original = output.read_bytes()

    with pytest.raises(FileExistsError, match="already exists"):
        builder.save_training_csv(
            sample_training,
            output,
        )

    assert output.read_bytes() == original


def test_explicit_overwrite_replaces_existing_output(
    protected_directory,
    sample_training,
):
    output = protected_directory / "training.csv"

    output.write_text("old dataset\n")

    builder.save_training_csv(
        sample_training,
        output,
        overwrite=True,
    )

    exported = pd.read_csv(output)

    assert len(exported) == 2
    assert exported.columns.tolist() == TRAINING_COLUMNS


def test_successful_export_leaves_no_temporary_files(
    protected_directory,
    sample_training,
):
    output = protected_directory / "training.csv"

    builder.save_training_csv(
        sample_training,
        output,
    )

    remaining = list(
        protected_directory.glob(".buyerpulse_*.csv")
    )

    assert remaining == []
