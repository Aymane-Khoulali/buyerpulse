"""Tests for BuyerPulse's Random Forest noise negative control."""

import csv

import numpy as np
import pandas as pd
import pytest

from scripts import analyze_random_noise_control as noise
from src.model import FEATURE_COLUMNS


class SyntheticClassifier:
    """Lightweight deterministic classifier for isolated tests."""

    classes_ = np.array([0, 1])

    def fit(self, X, y):
        self.columns_ = list(X.columns)
        return self

    def predict_proba(self, X):
        frame = pd.DataFrame(X)

        frequency = frame["frequency"].to_numpy(
            dtype=float
        )

        recency = frame["recency_days"].to_numpy(
            dtype=float
        )

        logits = 0.3 * frequency - 0.2 * recency

        probabilities = 1 / (1 + np.exp(-logits))

        return np.column_stack(
            [1 - probabilities, probabilities]
        )


def make_features(n=20):
    frame = pd.DataFrame({
        feature: np.linspace(0.1, 2.0, n)
        for feature in FEATURE_COLUMNS
    })

    frame["frequency"] = np.arange(
        n, dtype=float
    )

    frame["recency_days"] = np.arange(
        n, 0, -1, dtype=float
    )

    return frame


def sample_partitions():
    train = make_features(20)
    validation = make_features(10)

    y_train = np.array(
        [0] * 10 + [1] * 10,
        dtype=int,
    )

    y_validation = np.array(
        [0] * 5 + [1] * 5,
        dtype=int,
    )

    return train, y_train, validation, y_validation


def test_noise_column_is_added():
    train, _, validation, _ = sample_partitions()

    augmented_train, augmented_validation = (
        noise.create_noise_features(
            train, validation, seed=101
        )
    )

    assert noise.NOISE_COLUMN in augmented_train
    assert noise.NOISE_COLUMN in augmented_validation
    assert augmented_train.shape[1] == 8
    assert augmented_validation.shape[1] == 8


def test_noise_generation_is_reproducible():
    train, _, validation, _ = sample_partitions()

    first_train, first_validation = (
        noise.create_noise_features(
            train, validation, seed=101
        )
    )

    second_train, second_validation = (
        noise.create_noise_features(
            train, validation, seed=101
        )
    )

    pd.testing.assert_frame_equal(
        first_train, second_train
    )
    pd.testing.assert_frame_equal(
        first_validation, second_validation
    )


def test_different_seeds_generate_different_noise():
    train, _, validation, _ = sample_partitions()

    first, _ = noise.create_noise_features(
        train, validation, seed=101
    )

    second, _ = noise.create_noise_features(
        train, validation, seed=202
    )

    assert not np.array_equal(
        first[noise.NOISE_COLUMN].to_numpy(),
        second[noise.NOISE_COLUMN].to_numpy(),
    )


def test_original_matrices_are_not_modified():
    train, _, validation, _ = sample_partitions()

    original_train = train.copy(deep=True)
    original_validation = validation.copy(deep=True)

    noise.create_noise_features(
        train, validation, seed=101
    )

    pd.testing.assert_frame_equal(
        train, original_train
    )

    pd.testing.assert_frame_equal(
        validation, original_validation
    )


def test_rejects_invalid_noise_seed():
    train, _, validation, _ = sample_partitions()

    with pytest.raises(ValueError, match="seed"):
        noise.create_noise_features(
            train, validation, seed=True
        )


def test_rejects_existing_noise_column():
    train, _, validation, _ = sample_partitions()
    train[noise.NOISE_COLUMN] = 1.0

    with pytest.raises(ValueError, match="already exists"):
        noise.create_noise_features(
            train, validation, seed=101
        )


def test_noise_permutation_returns_finite_statistics():
    _, _, validation, y = sample_partitions()

    validation[noise.NOISE_COLUMN] = np.arange(
        len(validation), dtype=float
    )

    model = SyntheticClassifier().fit(validation, y)

    result = noise.evaluate_noise_importance(
        model,
        validation,
        y,
        seed=42,
        repeats=3,
    )

    assert np.isfinite(result["mean_ap_decrease"])
    assert np.isfinite(result["sd_ap_decrease"])
    assert result["sd_ap_decrease"] >= 0


def test_unused_noise_has_zero_permutation_importance():
    _, _, validation, y = sample_partitions()

    validation[noise.NOISE_COLUMN] = np.arange(
        len(validation), dtype=float
    )

    model = SyntheticClassifier().fit(validation, y)

    result = noise.evaluate_noise_importance(
        model,
        validation,
        y,
        seed=42,
        repeats=5,
    )

    assert result["mean_ap_decrease"] == pytest.approx(0)
    assert result["sd_ap_decrease"] == pytest.approx(0)


def test_permutation_rejects_missing_noise():
    _, _, validation, y = sample_partitions()
    model = SyntheticClassifier().fit(validation, y)

    with pytest.raises(ValueError, match="Missing"):
        noise.evaluate_noise_importance(
            model,
            validation,
            y,
            seed=42,
        )


@pytest.mark.parametrize("repeats", [0, -1, 1.5, True])
def test_permutation_rejects_invalid_repeats(repeats):
    _, _, validation, y = sample_partitions()

    validation[noise.NOISE_COLUMN] = 0.0
    model = SyntheticClassifier().fit(validation, y)

    with pytest.raises(ValueError, match="Repeats"):
        noise.evaluate_noise_importance(
            model,
            validation,
            y,
            seed=42,
            repeats=repeats,
        )


def test_experiment_runs_with_synthetic_model(monkeypatch):
    monkeypatch.setattr(
        noise,
        "build_random_forest_pipeline",
        SyntheticClassifier,
    )

    train, y_train, validation, y_validation = (
        sample_partitions()
    )

    records = noise.run_noise_experiment(
        train,
        y_train,
        validation,
        y_validation,
        seeds=(101, 202),
    )

    assert len(records) == 2
    assert all(
        row["evaluation_partition"] == "validation"
        for row in records
    )
    assert all(
        row["noise_permutation_repeats"] == 5
        for row in records
    )


def test_experiment_rejects_duplicate_seeds():
    train, y_train, validation, y_validation = (
        sample_partitions()
    )

    with pytest.raises(ValueError, match="unique"):
        noise.run_noise_experiment(
            train,
            y_train,
            validation,
            y_validation,
            seeds=(101, 101),
        )


def test_experiment_rejects_empty_seeds():
    train, y_train, validation, y_validation = (
        sample_partitions()
    )

    with pytest.raises(ValueError, match="At least one"):
        noise.run_noise_experiment(
            train,
            y_train,
            validation,
            y_validation,
            seeds=(),
        )


def test_real_csv_has_five_validation_runs():
    with noise.OUTPUT_PATH.open(
        newline="", encoding="utf-8"
    ) as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 5
    assert {int(row["noise_seed"]) for row in rows} == set(
        noise.NOISE_SEEDS
    )

    assert all(
        row["evaluation_partition"] == "validation"
        for row in rows
    )

    assert all(
        int(row["noise_permutation_repeats"]) == 5
        for row in rows
    )


def test_real_baseline_reproduces_original_rf():
    with noise.OUTPUT_PATH.open(
        newline="", encoding="utf-8"
    ) as handle:
        rows = list(csv.DictReader(handle))

    for row in rows:
        assert float(row["baseline_ap"]) == pytest.approx(
            noise.EXPECTED_RF_VALIDATION_AP,
            abs=1e-8,
        )
