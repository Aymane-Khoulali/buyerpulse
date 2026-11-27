"""Tests for BuyerPulse descriptive feature statistics."""

import numpy as np
import pandas as pd
import pytest

from scripts import analyze_feature_statistics as stats
from src.training_dataset import FEATURE_COLUMNS


def make_frame(n=4):
    """Create synthetic data with all seven required features."""
    values = np.arange(1, n + 1, dtype=float)

    return pd.DataFrame({
        feature: values.copy()
        for feature in FEATURE_COLUMNS
    })


def test_computes_statistics_for_seven_features():
    records = stats.compute_feature_statistics(
        make_frame(), "train"
    )

    assert len(records) == 7
    assert {row["feature"] for row in records} == set(
        FEATURE_COLUMNS
    )


def test_mean_and_sample_variance():
    records = stats.compute_feature_statistics(
        make_frame(), "train"
    )

    record = next(
        row for row in records
        if row["feature"] == "frequency"
    )

    assert record["mean"] == pytest.approx(2.5)
    assert record["variance"] == pytest.approx(5 / 3)
    assert record["standard_deviation"] == pytest.approx(
        np.sqrt(5 / 3)
    )
    assert record["median"] == pytest.approx(2.5)
    assert record["minimum"] == pytest.approx(1)
    assert record["maximum"] == pytest.approx(4)
    assert record["q1"] == pytest.approx(1.75)
    assert record["q3"] == pytest.approx(3.25)


def test_rejects_unsupported_partition():
    with pytest.raises(ValueError, match="Unsupported partition"):
        stats.compute_feature_statistics(
            make_frame(), "test"
        )


def test_rejects_missing_feature():
    frame = make_frame().drop(columns=["monetary"])

    with pytest.raises(ValueError, match="Missing feature"):
        stats.compute_feature_statistics(frame, "train")


def test_rejects_empty_partition():
    frame = make_frame().iloc[:0]

    with pytest.raises(ValueError, match="empty"):
        stats.compute_feature_statistics(frame, "train")


def test_rejects_single_observation():
    frame = make_frame(1)

    with pytest.raises(ValueError, match="At least two"):
        stats.compute_feature_statistics(frame, "train")


def test_rejects_missing_value():
    frame = make_frame()
    frame.loc[0, "frequency"] = np.nan

    with pytest.raises(ValueError, match="missing values"):
        stats.compute_feature_statistics(frame, "train")


@pytest.mark.parametrize("invalid", [np.inf, -np.inf])
def test_rejects_nonfinite_feature(invalid):
    frame = make_frame()
    frame.loc[0, "monetary"] = invalid

    with pytest.raises(ValueError, match="non-finite"):
        stats.compute_feature_statistics(frame, "train")


def test_builds_both_development_partitions(monkeypatch):
    monkeypatch.setattr(
        stats,
        "EXPECTED_SAMPLES",
        {"train": 4, "validation": 4},
    )

    train = make_frame()
    train["partition"] = "train"

    validation = make_frame()
    validation["partition"] = "validation"
    validation["monetary"] *= 10

    dataset = pd.concat(
        [train, validation],
        ignore_index=True,
    )

    records = stats.build_feature_statistics(dataset)

    assert len(records) == 14
    assert {row["partition"] for row in records} == {
        "train", "validation"
    }


def test_embargo_and_test_rows_do_not_affect_statistics(
    monkeypatch,
):
    monkeypatch.setattr(
        stats,
        "EXPECTED_SAMPLES",
        {"train": 4, "validation": 4},
    )

    train = make_frame()
    train["partition"] = "train"

    validation = make_frame()
    validation["partition"] = "validation"

    development = pd.concat(
        [train, validation],
        ignore_index=True,
    )

    baseline = stats.build_feature_statistics(development)

    extra = make_frame(4)
    extra["partition"] = [
        "test", "test", "embargo", "embargo"
    ]

    for feature in FEATURE_COLUMNS:
        extra[feature] = 999999

    combined = pd.concat(
        [development, extra],
        ignore_index=True,
    )

    assert stats.build_feature_statistics(combined) == baseline


def test_rejects_wrong_partition_size(monkeypatch):
    monkeypatch.setattr(
        stats,
        "EXPECTED_SAMPLES",
        {"train": 5, "validation": 4},
    )

    train = make_frame()
    train["partition"] = "train"

    validation = make_frame()
    validation["partition"] = "validation"

    dataset = pd.concat(
        [train, validation],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="expected 5 snapshots"):
        stats.build_feature_statistics(dataset)


def test_real_csv_contains_fourteen_records():
    import csv

    path = stats.OUTPUT_PATH

    with path.open(newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))

    assert len(records) == 14
    assert len({
        row["feature"] for row in records
    }) == 7
    assert {row["partition"] for row in records} == {
        "train", "validation"
    }
    assert all(
        int(row["missing_values"]) == 0
        for row in records
    )
