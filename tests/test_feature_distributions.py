"""Tests for BuyerPulse feature-distribution visualizations."""

import numpy as np
import pandas as pd
import pytest

from scripts import visualize_feature_distributions as viz
from src.training_dataset import FEATURE_COLUMNS


def make_dataset():
    """Synthetic train/validation data with all seven features."""
    frame = pd.DataFrame({
        "partition": [
            "train", "train", "train", "train",
            "validation", "validation",
            "validation", "validation",
        ]
    })

    values = np.arange(1, 9, dtype=float)

    for feature in FEATURE_COLUMNS:
        frame[feature] = values.copy()

    return frame


@pytest.fixture
def small_counts(monkeypatch):
    monkeypatch.setattr(
        viz,
        "EXPECTED_COUNTS",
        {"train": 4, "validation": 4},
    )


def test_valid_development_dataset(small_counts):
    frame = viz.validate_data(make_dataset())

    assert len(frame) == 8
    assert set(frame["partition"]) == {
        "train", "validation"
    }


def test_all_seven_features_have_labels():
    assert set(FEATURE_COLUMNS) == set(viz.FEATURE_LABELS)


def test_log_transform_is_correct():
    values = np.array([0.0, 1.0, 9.0])

    transformed = viz.display_values(
        "monetary",
        values,
    )

    np.testing.assert_allclose(
        transformed,
        np.log1p(values),
    )


def test_recency_is_not_log_transformed():
    values = np.array([1.0, 5.0, 10.0])

    result = viz.display_values(
        "recency_days",
        values,
    )

    np.testing.assert_array_equal(result, values)


def test_rejects_negative_log_values():
    with pytest.raises(ValueError, match="nonnegative"):
        viz.display_values(
            "monetary",
            np.array([-1.0, 2.0]),
        )


def test_rejects_missing_column(small_counts):
    frame = make_dataset().drop(columns=["monetary"])

    with pytest.raises(ValueError, match="Missing required"):
        viz.validate_data(frame)


def test_rejects_incorrect_partition_size(small_counts):
    frame = make_dataset().iloc[:-1]

    with pytest.raises(ValueError, match="validation"):
        viz.validate_data(frame)


@pytest.mark.parametrize("invalid", [np.inf, -np.inf, np.nan])
def test_rejects_nonfinite_data(small_counts, invalid):
    frame = make_dataset()
    frame.loc[0, "frequency"] = invalid

    with pytest.raises(ValueError, match="non-finite"):
        viz.validate_data(frame)


def test_rejects_negative_monetary_values(small_counts):
    frame = make_dataset()
    frame.loc[0, "monetary"] = -5.0

    with pytest.raises(ValueError, match="negative"):
        viz.validate_data(frame)


def test_test_and_embargo_rows_are_excluded(small_counts):
    frame = make_dataset()

    extras = frame.iloc[:2].copy()
    extras["partition"] = ["test", "embargo"]

    for feature in FEATURE_COLUMNS:
        extras[feature] = 999999.0

    combined = pd.concat(
        [frame, extras],
        ignore_index=True,
    )

    development = viz.validate_data(combined)

    assert len(development) == 8
    assert not development["partition"].isin(
        ["test", "embargo"]
    ).any()


def test_generates_valid_png(small_counts, tmp_path):
    frame = viz.validate_data(make_dataset())

    path = viz.create_feature_figure(
        frame,
        "monetary",
        tmp_path,
    )

    assert path.is_file()
    assert path.stat().st_size > 1000
    assert path.read_bytes().startswith(
        b"\x89PNG\r\n\x1a\n"
    )


def test_generates_untransformed_recency_png(
    small_counts,
    tmp_path,
):
    frame = viz.validate_data(make_dataset())

    path = viz.create_feature_figure(
        frame,
        "recency_days",
        tmp_path,
    )

    assert path.is_file()
    assert path.stat().st_size > 1000


def test_constant_feature_generates_png(
    small_counts,
    tmp_path,
):
    frame = viz.validate_data(make_dataset())
    frame["monetary"] = 5.0

    path = viz.create_feature_figure(
        frame,
        "monetary",
        tmp_path,
    )

    assert path.is_file()


def test_rejects_unknown_feature(tmp_path):
    with pytest.raises(ValueError, match="Unknown feature"):
        viz.create_feature_figure(
            make_dataset(),
            "nonexistent_feature",
            tmp_path,
        )


def test_rejects_empty_partition(tmp_path):
    frame = make_dataset()
    frame = frame.loc[
        frame["partition"] == "train"
    ]

    with pytest.raises(ValueError, match="No observations"):
        viz.create_feature_figure(
            frame,
            "frequency",
            tmp_path,
        )
