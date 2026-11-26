
"""Integration tests for Phase 9 finalist bootstrap analysis.

Use synthetic snapshots and fake models.

No real model training or held-out test evaluation.
"""

import numpy as np
import pandas as pd
import pytest

from scripts import analyze_finalists_bootstrap as analysis
from src.model import FEATURE_COLUMNS, TARGET_COLUMN


def make_dataset():
    """Create synthetic training, validation, and excluded rows."""
    rows = []

    periods = [
        ("2010-04-01", "train"),
        ("2010-05-01", "train"),
        ("2011-04-01", "validation"),
        ("2011-05-01", "validation"),
        ("2011-06-01", "embargo"),
        ("2011-08-01", "test"),
    ]

    for date, partition in periods:
        for customer in range(1, 9):
            row = {
                "Customer ID": customer,
                "ObservationDate": date,
                "partition": partition,
                TARGET_COLUMN: customer % 2,
            }

            for feature in FEATURE_COLUMNS:
                row[feature] = float(customer)

            rows.append(row)

    return pd.DataFrame(rows)


class FakeModel:
    classes_ = np.array([0, 1])

    def __init__(self, offset=0.0):
        self.offset = offset

    def predict_proba(self, X):
        values = X["frequency"].to_numpy(dtype=float)

        positive = np.clip(
            values / 10.0 + self.offset,
            0.01,
            0.99,
        )

        return np.column_stack([
            1.0 - positive,
            positive,
        ])


def install_fake_trainers(monkeypatch):
    """Replace expensive trainers with deterministic models."""
    called = []

    def make_trainer(name, offset):
        def trainer(dataset):
            called.append(name)
            assert not dataset.empty
            return FakeModel(offset), {}

        return trainer

    monkeypatch.setattr(
        analysis,
        "MODEL_TRAINERS",
        {
            "chronological_stacking": make_trainer(
                "chronological_stacking", 0.02
            ),
            "random_forest": make_trainer(
                "random_forest", 0.00
            ),
            "xgboost": make_trainer(
                "xgboost", -0.02
            ),
        },
    )

    return called


def test_returns_two_comparisons(monkeypatch):
    install_fake_trainers(monkeypatch)

    result = analysis.analyze_finalists_bootstrap(
        make_dataset(),
        n_iterations=20,
    )

    assert len(result) == 2

    assert set(result["reference_model"]) == {
        "random_forest",
        "xgboost",
    }

    assert set(result["candidate_model"]) == {
        "chronological_stacking",
    }


def test_trains_each_finalist_once(monkeypatch):
    called = install_fake_trainers(monkeypatch)

    analysis.analyze_finalists_bootstrap(
        make_dataset(),
        n_iterations=20,
    )

    assert called == [
        "chronological_stacking",
        "random_forest",
        "xgboost",
    ]


def test_validation_sample_counts(monkeypatch):
    install_fake_trainers(monkeypatch)

    result = analysis.analyze_finalists_bootstrap(
        make_dataset(),
        n_iterations=20,
    )

    assert (result["validation_samples"] == 16).all()
    assert (result["unique_customers"] == 8).all()


def test_customer_snapshots_are_aligned(monkeypatch):
    install_fake_trainers(monkeypatch)

    captured = []
    original_bootstrap = analysis.paired_cluster_bootstrap_ap

    def inspect_bootstrap(**kwargs):
        captured.append(kwargs)
        return original_bootstrap(**kwargs)

    monkeypatch.setattr(
        analysis,
        "paired_cluster_bootstrap_ap",
        inspect_bootstrap,
    )

    dataset = make_dataset()

    analysis.analyze_finalists_bootstrap(
        dataset,
        n_iterations=20,
    )

    assert len(captured) == 2

    expected = dataset.loc[
        dataset["partition"].eq("validation")
    ]

    for call in captured:
        np.testing.assert_array_equal(
            call["customer_ids"],
            expected["Customer ID"].to_numpy(),
        )

        np.testing.assert_array_equal(
            call["y_true"],
            expected[TARGET_COLUMN].to_numpy(),
        )

        assert set(call["model_scores"]) == {
            "chronological_stacking",
            "random_forest",
            "xgboost",
        }

        assert all(
            len(scores) == len(expected)
            for scores in call["model_scores"].values()
        )


def test_bootstrap_is_reproducible(monkeypatch):
    install_fake_trainers(monkeypatch)

    first = analysis.analyze_finalists_bootstrap(
        make_dataset(),
        n_iterations=30,
        random_state=42,
    )

    second = analysis.analyze_finalists_bootstrap(
        make_dataset(),
        n_iterations=30,
        random_state=42,
    )

    pd.testing.assert_frame_equal(first, second)


def test_returns_aggregate_results_only(monkeypatch):
    install_fake_trainers(monkeypatch)

    result = analysis.analyze_finalists_bootstrap(
        make_dataset(),
        n_iterations=20,
    )

    forbidden = {
        "Customer ID",
        "ObservationDate",
        "partition",
        TARGET_COLUMN,
        "customer_ids",
        "y_true",
        "model_scores",
        "sampled_rows",
    }

    assert forbidden.isdisjoint(result.columns)


def test_rejects_missing_validation_month(monkeypatch):
    install_fake_trainers(monkeypatch)

    dataset = make_dataset()

    dataset = dataset.loc[
        ~(
            dataset["partition"].eq("validation")
            & dataset["ObservationDate"].eq("2011-05-01")
        )
    ]

    with pytest.raises(ValueError, match="Expected exactly"):
        analysis.analyze_finalists_bootstrap(
            dataset,
            n_iterations=20,
        )


def test_invalid_iteration_count_is_rejected(monkeypatch):
    install_fake_trainers(monkeypatch)

    with pytest.raises(ValueError, match="n_iterations"):
        analysis.analyze_finalists_bootstrap(
            make_dataset(),
            n_iterations=1,
        )


def test_no_excluded_rows_in_prediction_features(monkeypatch):
    """Check that predictions use validation observations only."""
    observed_sizes = []

    class TrackingModel(FakeModel):
        def predict_proba(self, X):
            observed_sizes.append(len(X))
            return super().predict_proba(X)

    def trainer(dataset):
        return TrackingModel(), {}

    monkeypatch.setattr(
        analysis,
        "MODEL_TRAINERS",
        {
            "chronological_stacking": trainer,
            "random_forest": trainer,
            "xgboost": trainer,
        },
    )

    analysis.analyze_finalists_bootstrap(
        make_dataset(),
        n_iterations=20,
    )

    assert observed_sizes == [16, 16, 16]
