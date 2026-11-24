"""Tests for validation-only behavioral error analysis."""

import numpy as np
import pandas as pd
import pytest

from scripts import analyze_behavioral_errors as module
from tests.test_temporal_robustness import make_dataset


def make_dataset_with_forbidden_rows():
    """Add test/embargo rows that must never be predicted."""
    dataset = make_dataset()

    forbidden = dataset.iloc[:2].copy()
    forbidden["Customer ID"] = [9001, 9002]
    forbidden["partition"] = ["test", "embargo"]
    forbidden["ObservationDate"] = [
        "2011-08-01",
        "2011-09-01",
    ]

    return pd.concat(
        [dataset, forbidden],
        ignore_index=True,
    )


def install_fake_trainers(monkeypatch, predictions):
    """Replace model training with deterministic synthetic scores."""
    calls = []

    class FakeModel:
        classes_ = np.array([0, 1])

        def predict_proba(self, features):
            calls.append(len(features))
            assert len(features) == len(predictions)

            return np.column_stack(
                [1 - predictions, predictions]
            )

    def fake_trainer(dataset):
        return FakeModel(), {}

    monkeypatch.setattr(
        module,
        "MODEL_TRAINERS",
        {
            "logistic_regression": fake_trainer,
            "decision_tree": fake_trainer,
            "knn": fake_trainer,
        },
    )

    return calls


def test_behavioral_output_aggregate_only(monkeypatch):
    """Returned results must not contain customer-level columns."""
    scores = np.array([
        0.1, 0.9, 0.8, 0.2,
        0.3, 0.7, 0.6, 0.4,
    ])

    install_fake_trainers(monkeypatch, scores)

    result = module.analyze_behavioral_errors(
        make_dataset()
    )

    assert "Customer ID" not in result.columns
    assert "ObservationDate" not in result.columns
    assert "model_score" not in result.columns

    assert set(result["model"]) == {
        "logistic_regression",
        "decision_tree",
        "knn",
    }

    assert set(result["period"]) == {
        "combined",
        "2011-04",
        "2011-05",
    }

    assert set(result["feature"]) == {
        "recency_days",
        "frequency",
        "monetary",
    }


def test_forbidden_rows_never_predicted(monkeypatch):
    """Train/test/embargo rows must not enter predict_proba."""
    scores = np.array([
        0.1, 0.9, 0.8, 0.2,
        0.3, 0.7, 0.6, 0.4,
    ])

    calls = install_fake_trainers(
        monkeypatch,
        scores,
    )

    module.analyze_behavioral_errors(
        make_dataset_with_forbidden_rows()
    )

    assert calls == [8, 8, 8]


def test_error_counts_reconcile(monkeypatch):
    """Each feature's aggregates must reconcile across periods."""
    scores = np.array([
        0.1, 0.9, 0.8, 0.2,
        0.3, 0.7, 0.6, 0.4,
    ])

    install_fake_trainers(monkeypatch, scores)

    result = module.analyze_behavioral_errors(
        make_dataset(),
        n_bins=2,
    )

    for model_name in result["model"].unique():
        for feature in result["feature"].unique():
            combined = result.loc[
                result["model"].eq(model_name)
                & result["period"].eq("combined")
                & result["feature"].eq(feature)
            ]

            monthly = result.loc[
                result["model"].eq(model_name)
                & result["period"].isin(
                    ["2011-04", "2011-05"]
                )
                & result["feature"].eq(feature)
            ]

            assert combined["samples"].sum() == 8
            assert monthly["samples"].sum() == 8

            assert (
                combined["false_positives"].sum()
                == monthly["false_positives"].sum()
            )
            assert (
                combined["false_negatives"].sum()
                == monthly["false_negatives"].sum()
            )


def test_zero_denominator_rates(monkeypatch):
    """Error rates with no eligible class have NaN denominators."""
    scores = np.array([
        0.1, 0.9, 0.8, 0.2,
        0.3, 0.7, 0.6, 0.4,
    ])

    install_fake_trainers(monkeypatch, scores)

    result = module.analyze_behavioral_errors(
        make_dataset(),
        n_bins=4,
    )

    assert result["false_positive_rate"].isna().any()
    assert result["false_negative_rate"].isna().any()


def test_missing_feature_rejected(monkeypatch):
    """Missing behavior features must fail before prediction."""
    scores = np.full(8, 0.5)
    calls = install_fake_trainers(monkeypatch, scores)

    dataset = make_dataset().drop(
        columns=["monetary"]
    )

    with pytest.raises(ValueError, match="Missing required"):
        module.analyze_behavioral_errors(dataset)

    assert calls == []


def test_invalid_probability_rejected(monkeypatch):
    """Non-finite model probabilities must never enter aggregation."""
    scores = np.array([
        0.1, 0.9, np.nan, 0.2,
        0.3, 0.7, 0.6, 0.4,
    ])

    install_fake_trainers(monkeypatch, scores)

    with pytest.raises(ValueError):
        module.analyze_behavioral_errors(
            make_dataset()
        )


def test_no_files_written(monkeypatch, tmp_path):
    """The analysis itself does not export prediction records."""
    scores = np.full(8, 0.5)
    install_fake_trainers(monkeypatch, scores)

    monkeypatch.chdir(tmp_path)

    module.analyze_behavioral_errors(
        make_dataset()
    )

    assert list(tmp_path.iterdir()) == []
