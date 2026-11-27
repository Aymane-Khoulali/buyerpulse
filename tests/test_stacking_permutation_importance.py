"""Tests for validation-only Stacking permutation importance."""

import numpy as np
import pandas as pd
import pytest

from scripts import analyze_stacking_permutation_importance as importance
from src.model import FEATURE_COLUMNS


class SyntheticClassifier:
    """Deterministic predictor for isolated importance tests."""

    classes_ = np.array([0, 1])

    def predict_proba(self, X):
        values = pd.DataFrame(X)

        frequency = values["frequency"].to_numpy(dtype=float)
        recency = values["recency_days"].to_numpy(dtype=float)

        logits = (
            0.7 * frequency
            - 0.3 * recency
        )

        probabilities = 1 / (1 + np.exp(-logits))

        return np.column_stack([
            1 - probabilities,
            probabilities,
        ])


def sample_data():
    """Create valid synthetic observations with both classes."""
    n = 20

    frame = pd.DataFrame({
        feature: np.linspace(0.1, 2.0, n)
        for feature in FEATURE_COLUMNS
    })

    frame["frequency"] = np.arange(n, dtype=float)
    frame["recency_days"] = np.arange(
        n, 0, -1, dtype=float
    )

    labels = np.array(
        [0] * 10 + [1] * 10,
        dtype=int,
    )

    return frame, labels


def calculate(X=None, y=None, **kwargs):
    default_X, default_y = sample_data()

    if X is None:
        X = default_X
    if y is None:
        y = default_y

    return importance.compute_permutation_importance(
        SyntheticClassifier(),
        X,
        y,
        **kwargs,
    )


def test_returns_seven_feature_records():
    records = calculate()

    assert len(records) == 7
    assert {r["feature"] for r in records} == set(
        FEATURE_COLUMNS
    )


def test_results_are_ranked():
    records = calculate()

    assert [r["rank"] for r in records] == list(
        range(1, 8)
    )

    decreases = [
        r["mean_ap_decrease"]
        for r in records
    ]

    assert decreases == sorted(
        decreases, reverse=True
    )


def test_results_are_validation_only():
    records = calculate()

    assert all(
        r["evaluation_partition"] == "validation"
        for r in records
    )


def test_seed_produces_identical_results():
    first = calculate(random_seed=42)
    second = calculate(random_seed=42)

    assert first == second


def test_original_feature_frame_is_unchanged():
    X, y = sample_data()
    original = X.copy(deep=True)

    calculate(X, y)

    pd.testing.assert_frame_equal(X, original)


def test_baseline_ap_is_preserved_across_features():
    records = calculate()

    baseline_scores = {
        r["baseline_average_precision"]
        for r in records
    }

    assert len(baseline_scores) == 1
    assert all(
        0 <= value <= 1
        for value in baseline_scores
    )


def test_single_repeat_has_zero_standard_deviation():
    records = calculate(n_repeats=1)

    assert all(r["repeats"] == 1 for r in records)
    assert all(
        r["std_ap_decrease"] == 0
        for r in records
    )


@pytest.mark.parametrize(
    "invalid",
    [0, -1, 1.5, True],
)
def test_rejects_invalid_repeat_count(invalid):
    with pytest.raises(ValueError, match="n_repeats"):
        calculate(n_repeats=invalid)


@pytest.mark.parametrize(
    "invalid",
    [-1, 1.5, True],
)
def test_rejects_invalid_random_seed(invalid):
    with pytest.raises(ValueError, match="random_seed"):
        calculate(random_seed=invalid)


def test_rejects_wrong_feature_order():
    X, y = sample_data()

    X = X.loc[:, list(reversed(FEATURE_COLUMNS))]

    with pytest.raises(ValueError, match="feature order"):
        calculate(X, y)


def test_rejects_missing_feature():
    X, y = sample_data()
    X = X.drop(columns=["frequency"])

    with pytest.raises(ValueError, match="feature order"):
        calculate(X, y)


def test_rejects_mismatched_targets():
    X, y = sample_data()

    with pytest.raises(ValueError, match="align"):
        calculate(X, y[:-1])


def test_rejects_one_target_class():
    X, _ = sample_data()
    labels = np.zeros(len(X), dtype=int)

    with pytest.raises(ValueError, match="both binary"):
        calculate(X, labels)


def test_rejects_nonfinite_features():
    X, y = sample_data()
    X.loc[0, "monetary"] = np.inf

    with pytest.raises(ValueError, match="finite"):
        calculate(X, y)


def test_real_importance_csv_has_seven_features():
    import csv

    path = importance.OUTPUT_PATH

    with path.open(newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))

    assert len(records) == 7
    assert {r["feature"] for r in records} == set(
        FEATURE_COLUMNS
    )

    assert all(
        row["evaluation_partition"] == "validation"
        for row in records
    )

    assert all(
        int(row["repeats"]) == 5
        for row in records
    )


def test_real_frequency_is_top_ranked_feature():
    import csv

    with importance.OUTPUT_PATH.open(
        newline="", encoding="utf-8"
    ) as handle:
        records = list(csv.DictReader(handle))

    assert records[0]["feature"] == "frequency"
    assert float(
        records[0]["mean_ap_decrease"]
    ) == pytest.approx(0.088584, abs=1e-5)
