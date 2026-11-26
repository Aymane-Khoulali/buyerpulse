
"""Tests for Phase 9 validation-only finalist robustness."""

import numpy as np
import pandas as pd
import pytest

from scripts import analyze_finalists_robustness as analysis
from src.model import FEATURE_COLUMNS, TARGET_COLUMN


def make_dataset():
    """Build synthetic chronological customer snapshots."""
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
    """Provide predictable probabilities without fitting."""

    classes_ = np.array([0, 1])

    def predict_proba(self, X):
        values = X["frequency"].to_numpy(dtype=float)
        probabilities = np.clip(values / 10.0, 0.01, 0.99)

        return np.column_stack(
            [1.0 - probabilities, probabilities]
        )


def fake_trainers(monkeypatch):
    """Replace expensive training with deterministic fake models."""

    def trainer(dataset):
        assert not dataset.empty
        return FakeModel(), {}

    monkeypatch.setattr(
        analysis,
        "FINALIST_TRAINERS",
        {
            "chronological_stacking": trainer,
            "random_forest": trainer,
            "xgboost": trainer,
        },
    )


def test_three_finalists_and_two_months(monkeypatch):
    fake_trainers(monkeypatch)

    results = analysis.analyze_finalists_robustness(
        make_dataset()
    )

    assert len(results) == 6

    assert set(results["model"]) == {
        "chronological_stacking",
        "random_forest",
        "xgboost",
    }

    assert set(results["month"]) == {
        "2011-04",
        "2011-05",
    }


def test_monthly_counts_reconcile(monkeypatch):
    fake_trainers(monkeypatch)

    results = analysis.analyze_finalists_robustness(
        make_dataset()
    )

    assert (results["samples"] == 8).all()

    assert (
        results["positives"] + results["negatives"]
        == results["samples"]
    ).all()

    assert (
        results["tn"]
        + results["fp"]
        + results["fn"]
        + results["tp"]
        == results["samples"]
    ).all()


def test_returns_only_aggregate_metrics(monkeypatch):
    fake_trainers(monkeypatch)

    results = analysis.analyze_finalists_robustness(
        make_dataset()
    )

    forbidden = {
        "Customer ID",
        "ObservationDate",
        "partition",
        TARGET_COLUMN,
        "y_score",
        "prediction",
    }

    assert forbidden.isdisjoint(results.columns)


def test_excludes_non_validation_rows(monkeypatch):
    fake_trainers(monkeypatch)

    dataset = make_dataset()

    results = analysis.analyze_finalists_robustness(
        dataset
    )

    # There are 16 validation snapshots, not 48 total rows.
    for _, group in results.groupby("model"):
        assert group["samples"].sum() == 16

    assert set(results["month"]) == {
        "2011-04",
        "2011-05",
    }


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1, float("nan"), True, "0.5"],
)
def test_rejects_invalid_thresholds(threshold):
    with pytest.raises(ValueError, match="Threshold"):
        analysis.analyze_finalists_robustness(
            make_dataset(),
            threshold=threshold,
        )


def test_rejects_missing_validation_month():
    dataset = make_dataset()

    dataset = dataset.loc[
        ~(
            dataset["partition"].eq("validation")
            & dataset["ObservationDate"].eq("2011-05-01")
        )
    ].copy()

    with pytest.raises(ValueError, match="Expected exactly"):
        analysis.analyze_finalists_robustness(dataset)


def test_rejects_duplicate_validation_keys():
    dataset = make_dataset()

    duplicate = dataset.loc[
        dataset["partition"].eq("validation")
    ].iloc[[0]]

    dataset = pd.concat(
        [dataset, duplicate],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="Duplicate"):
        analysis.analyze_finalists_robustness(dataset)


def test_fixed_threshold_is_reported(monkeypatch):
    fake_trainers(monkeypatch)

    results = analysis.analyze_finalists_robustness(
        make_dataset(),
        threshold=0.4,
    )

    assert (results["threshold"] == 0.4).all()
