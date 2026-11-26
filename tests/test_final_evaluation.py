
"""Synthetic tests for BuyerPulse's frozen held-out evaluator.

These tests never load the real dataset or train real models.
"""

import numpy as np
import pandas as pd
import pytest

from src import final_evaluation as final
from src.model import FEATURE_COLUMNS, TARGET_COLUMN


def make_dataset():
    """Construct synthetic chronological snapshots."""
    rows = []

    periods = [
        ("2010-04-01", "train"),
        ("2010-05-01", "train"),
        ("2010-06-01", "train"),
        ("2011-04-01", "validation"),
        ("2011-05-01", "validation"),
        ("2011-06-01", "embargo"),
        ("2011-08-01", "test"),
        ("2011-09-01", "test"),
        ("2011-10-01", "test"),
    ]

    for date, partition in periods:
        for customer in range(1, 7):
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


class FakeStacking:
    """Record fitting and prediction calls without real training."""

    classes_ = np.array([0, 1])

    fitted_instances = []

    def __init__(self, horizon_days):
        self.horizon_days = horizon_days
        self.fit_rows = None
        self.fit_labels = None
        self.fit_dates = None
        self.prediction_rows = None

        self.fitted_instances.append(self)

    def fit(self, X, y, observation_dates):
        self.fit_rows = X.copy()
        self.fit_labels = np.asarray(y).copy()
        self.fit_dates = pd.to_datetime(
            observation_dates
        ).copy()
        return self

    def predict_proba(self, X):
        self.prediction_rows = X.copy()

        values = X["frequency"].to_numpy(dtype=float)

        probabilities = np.clip(
            values / 10.0,
            0.01,
            0.99,
        )

        return np.column_stack([
            1.0 - probabilities,
            probabilities,
        ])


@pytest.fixture
def fake_stacking(monkeypatch):
    FakeStacking.fitted_instances = []

    monkeypatch.setattr(
        final,
        "ChronologicalStackingClassifier",
        FakeStacking,
    )

    return FakeStacking


def test_preparation_excludes_other_partitions():
    train, test = final.prepare_frozen_evaluation(
        make_dataset()
    )

    assert len(train) == 18
    assert len(test) == 18

    assert train["partition"].eq("train").all()
    assert test["partition"].eq("test").all()


def test_preparation_preserves_original_dataset():
    dataset = make_dataset()
    original = dataset.copy(deep=True)

    final.prepare_frozen_evaluation(dataset)

    pd.testing.assert_frame_equal(
        dataset,
        original,
    )


def test_train_and_test_dates_are_separated():
    train, test = final.prepare_frozen_evaluation(
        make_dataset()
    )

    assert (
        train["ObservationDate"].max()
        + pd.Timedelta(days=60)
        <= test["ObservationDate"].min()
    )


def test_fits_only_training_partition(fake_stacking):
    dataset = make_dataset()

    final.evaluate_frozen_held_out(dataset)

    assert len(fake_stacking.fitted_instances) == 1

    model = fake_stacking.fitted_instances[0]

    assert len(model.fit_rows) == 18
    assert len(model.fit_labels) == 18

    expected_train = dataset.loc[
        dataset["partition"].eq("train")
    ]

    np.testing.assert_array_equal(
        model.fit_labels,
        expected_train[TARGET_COLUMN].to_numpy(),
    )

    assert set(
        model.fit_dates.dt.strftime("%Y-%m")
    ) == {
        "2010-04",
        "2010-05",
        "2010-06",
    }


def test_predicts_only_test_partition(fake_stacking):
    final.evaluate_frozen_held_out(
        make_dataset()
    )

    model = fake_stacking.fitted_instances[0]

    assert len(model.prediction_rows) == 18

    assert list(model.prediction_rows.columns) == list(
        FEATURE_COLUMNS
    )


def test_uses_frozen_horizon_and_threshold(fake_stacking):
    result = final.evaluate_frozen_held_out(
        make_dataset()
    )

    model = fake_stacking.fitted_instances[0]

    assert model.horizon_days == 60
    assert result["threshold"] == 0.50
    assert result["prediction_horizon_days"] == 60


def test_reports_expected_aggregate_metrics(fake_stacking):
    result = final.evaluate_frozen_held_out(
        make_dataset()
    )

    assert result["model"] == "chronological_stacking"
    assert result["freeze_commit"] == "591e135"
    assert result["evaluation_partition"] == "test"

    assert result["training_samples"] == 18
    assert result["test_samples"] == 18
    assert result["test_unique_customers"] == 6

    assert result["samples"] == 18
    assert result["positives"] == 9
    assert result["negatives"] == 9

    assert (
        result["tn"]
        + result["fp"]
        + result["fn"]
        + result["tp"]
        == 18
    )

    assert 0 <= result["average_precision"] <= 1


def test_never_returns_customer_level_predictions(fake_stacking):
    result = final.evaluate_frozen_held_out(
        make_dataset()
    )

    forbidden = {
        "Customer ID",
        "customer_ids",
        "ObservationDate",
        "test_scores",
        "predictions",
        "y_true",
        "y_test",
    }

    assert forbidden.isdisjoint(result)

    assert isinstance(result["average_precision"], float)


def test_rejects_wrong_partition_assignment():
    dataset = make_dataset()

    mask = (
        dataset["ObservationDate"].eq("2011-08-01")
        & dataset["partition"].eq("test")
    )

    dataset.loc[mask, "partition"] = "validation"

    with pytest.raises(ValueError, match="Partition mismatch"):
        final.prepare_frozen_evaluation(dataset)


def test_rejects_missing_test_month():
    dataset = make_dataset()

    dataset = dataset.loc[
        ~dataset["ObservationDate"].eq("2011-09-01")
    ].copy()

    with pytest.raises(
        ValueError,
        match="Unexpected held-out test months",
    ):
        final.prepare_frozen_evaluation(dataset)


def test_rejects_duplicate_snapshot_keys():
    dataset = make_dataset()

    duplicate = dataset.iloc[[0]].copy()

    dataset = pd.concat(
        [dataset, duplicate],
        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate customer-snapshot keys",
    ):
        final.prepare_frozen_evaluation(dataset)


def test_rejects_missing_feature_column():
    dataset = make_dataset().drop(
        columns=["recency_days"]
    )

    with pytest.raises(ValueError, match="Missing dataset columns"):
        final.prepare_frozen_evaluation(dataset)


def test_rejects_nonfinite_test_features():
    dataset = make_dataset()

    mask = dataset["partition"].eq("test")
    first_test_index = dataset.index[mask][0]

    dataset.loc[first_test_index, "frequency"] = np.nan

    with pytest.raises(ValueError, match="non-finite"):
        final.prepare_frozen_evaluation(dataset)


def test_rejects_nonbinary_test_labels():
    dataset = make_dataset()

    mask = dataset["partition"].eq("test")
    first_test_index = dataset.index[mask][0]

    dataset.loc[first_test_index, TARGET_COLUMN] = 2

    with pytest.raises(ValueError, match="binary"):
        final.prepare_frozen_evaluation(dataset)


def test_rejects_missing_customer_id():
    dataset = make_dataset()

    dataset.loc[0, "Customer ID"] = np.nan

    with pytest.raises(ValueError, match="cannot be missing"):
        final.prepare_frozen_evaluation(dataset)
