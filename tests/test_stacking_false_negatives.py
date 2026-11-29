"""Tests for BuyerPulse Stacking false-negative diagnostics."""

import csv

import numpy as np
import pandas as pd
import pytest

from scripts import analyze_stacking_false_negatives as diag
from src.model import FEATURE_COLUMNS


def sample_data():
    """Synthetic validation examples spanning both classes."""
    n = 10

    X = pd.DataFrame({
        feature: np.arange(1, n + 1, dtype=float)
        for feature in FEATURE_COLUMNS
    })

    y = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])

    scores = np.array([
        0.10, 0.25, 0.49, 0.65, 0.90,
        0.15, 0.35, 0.55, 0.75, 0.95,
    ])

    return X, y, scores


def test_validates_aligned_predictions():
    X, y, scores = sample_data()

    frame, labels, probabilities = (
        diag.validate_predictions(X, y, scores)
    )

    assert len(frame) == 10
    assert len(labels) == 10
    assert len(probabilities) == 10


def test_rejects_wrong_feature_order():
    X, y, scores = sample_data()
    X = X.loc[:, list(reversed(FEATURE_COLUMNS))]

    with pytest.raises(ValueError, match="feature"):
        diag.validate_predictions(X, y, scores)


def test_rejects_mismatched_lengths():
    X, y, scores = sample_data()

    with pytest.raises(ValueError, match="align"):
        diag.validate_predictions(X, y[:-1], scores)


def test_rejects_empty_validation_data():
    X, y, scores = sample_data()

    with pytest.raises(ValueError, match="empty"):
        diag.validate_predictions(
            X.iloc[:0],
            y[:0],
            scores[:0],
        )


def test_rejects_single_target_class():
    X, _, scores = sample_data()
    y = np.zeros(len(X), dtype=int)

    with pytest.raises(ValueError, match="Both target"):
        diag.validate_predictions(X, y, scores)


def test_rejects_nonfinite_features():
    X, y, scores = sample_data()
    X.loc[0, "frequency"] = np.inf

    with pytest.raises(ValueError, match="finite"):
        diag.validate_predictions(X, y, scores)


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_rejects_nonfinite_probabilities(invalid):
    X, y, scores = sample_data()
    scores[0] = invalid

    with pytest.raises(ValueError, match="finite"):
        diag.validate_predictions(X, y, scores)


@pytest.mark.parametrize("invalid", [-0.01, 1.01])
def test_rejects_invalid_probability_range(invalid):
    X, y, scores = sample_data()
    scores[0] = invalid

    with pytest.raises(ValueError, match="probabilities"):
        diag.validate_predictions(X, y, scores)


def test_score_bands_cover_all_observations():
    _, y, scores = sample_data()

    rows = diag.analyze_score_bands(y, scores)

    assert len(rows) == 10
    assert sum(row["snapshots"] for row in rows) == 10
    assert sum(row["actual_positives"] for row in rows) == 5
    assert sum(row["actual_negatives"] for row in rows) == 5


def test_score_band_upper_boundary_is_included():
    y = np.array([0, 1])
    scores = np.array([0.0, 1.0])

    rows = diag.analyze_score_bands(y, scores)

    assert rows[0]["actual_negatives"] == 1
    assert rows[-1]["actual_positives"] == 1


def test_score_bands_reproduce_false_negative_count():
    _, y, scores = sample_data()

    rows = diag.analyze_score_bands(y, scores)

    missed = sum(
        row["actual_positives"]
        for row in rows
        if row["below_frozen_threshold"]
    )

    assert missed == 3


def test_profiles_compare_false_negatives_and_true_positives():
    X, y, scores = sample_data()

    rows = diag.analyze_positive_profiles(X, y, scores)

    assert len(rows) == 14

    assert {row["group"] for row in rows} == {
        "false_negative",
        "true_positive",
    }

    fn = next(
        row for row in rows
        if row["group"] == "false_negative"
        and row["feature"] == "frequency"
    )

    tp = next(
        row for row in rows
        if row["group"] == "true_positive"
        and row["feature"] == "frequency"
    )

    assert fn["snapshots"] == 3
    assert tp["snapshots"] == 2
    assert fn["median"] == pytest.approx(2.0)
    assert tp["median"] == pytest.approx(4.5)


def test_profiles_reject_empty_false_negative_group():
    X, y, scores = sample_data()

    scores[:5] = 0.9

    with pytest.raises(ValueError, match="empty group"):
        diag.analyze_positive_profiles(X, y, scores)


def test_threshold_scenario_confusion_matrix():
    _, y, scores = sample_data()

    rows = diag.analyze_threshold_scenarios(
        y, scores, thresholds=(0.5,)
    )

    assert len(rows) == 1

    result = rows[0]

    assert result["tn"] == 2
    assert result["fp"] == 3
    assert result["fn"] == 3
    assert result["tp"] == 2
    assert result["scenario_type"] == "frozen"
    assert result["evaluation_partition"] == "validation"


def test_lower_threshold_reduces_false_negatives():
    _, y, scores = sample_data()

    rows = diag.analyze_threshold_scenarios(
        y, scores, thresholds=(0.3, 0.5, 0.7)
    )

    assert rows[0]["fn"] <= rows[1]["fn"]
    assert rows[1]["fn"] <= rows[2]["fn"]

    assert rows[0]["fp"] >= rows[1]["fp"]
    assert rows[1]["fp"] >= rows[2]["fp"]


def test_exploratory_scenarios_are_explicitly_labeled():
    _, y, scores = sample_data()

    rows = diag.analyze_threshold_scenarios(
        y, scores, thresholds=(0.3, 0.5)
    )

    assert rows[0]["scenario_type"] == "exploratory"
    assert rows[1]["scenario_type"] == "frozen"


@pytest.mark.parametrize("threshold", [-0.1, 1.1, np.nan])
def test_rejects_invalid_threshold(threshold):
    _, y, scores = sample_data()

    with pytest.raises(ValueError, match="Threshold"):
        diag.analyze_threshold_scenarios(
            y, scores, thresholds=(threshold,)
        )


def test_rejects_empty_threshold_list():
    _, y, scores = sample_data()

    with pytest.raises(ValueError, match="At least one"):
        diag.analyze_threshold_scenarios(
            y, scores, thresholds=()
        )


def test_csv_writer_uses_unix_line_endings(tmp_path):
    path = tmp_path / "results.csv"

    diag.write_csv(
        path,
        [{"threshold": 0.5, "fn": 3}],
    )

    assert path.is_file()
    assert b"\r" not in path.read_bytes()

    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 1


def test_csv_writer_rejects_empty_records(tmp_path):
    with pytest.raises(ValueError, match="empty"):
        diag.write_csv(
            tmp_path / "empty.csv",
            [],
        )


def test_real_diagnostic_tables():
    expected = {
        "stacking_validation_score_distribution.csv": 10,
        "stacking_false_negative_profiles.csv": 14,
        "stacking_validation_threshold_scenarios.csv": 11,
    }

    for filename, count in expected.items():
        path = diag.OUTPUT_DIR / filename

        with path.open(
            newline="", encoding="utf-8"
        ) as handle:
            rows = list(csv.DictReader(handle))

        assert len(rows) == count
        assert all(
            row["evaluation_partition"] == "validation"
            for row in rows
        )


def test_real_frozen_confusion_matrix():
    path = (
        diag.OUTPUT_DIR
        / "stacking_validation_threshold_scenarios.csv"
    )

    with path.open(
        newline="", encoding="utf-8"
    ) as handle:
        rows = list(csv.DictReader(handle))

    frozen = next(
        row for row in rows
        if float(row["threshold"]) == 0.5
    )

    assert int(frozen["tn"]) == 6466
    assert int(frozen["fp"]) == 357
    assert int(frozen["fn"]) == 1686
    assert int(frozen["tp"]) == 1029
    assert frozen["scenario_type"] == "frozen"


def test_real_score_bands_account_for_all_false_negatives():
    path = (
        diag.OUTPUT_DIR
        / "stacking_validation_score_distribution.csv"
    )

    with path.open(
        newline="", encoding="utf-8"
    ) as handle:
        rows = list(csv.DictReader(handle))

    missed = sum(
        int(row["actual_positives"])
        for row in rows
        if row["below_frozen_threshold"] == "True"
    )

    assert missed == 1686
