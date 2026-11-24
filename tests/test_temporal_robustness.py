"""Synthetic tests for monthly BuyerPulse robustness analysis."""

import numpy as np
import pandas as pd
import pytest

from scripts.analyze_temporal_robustness import (
    analyze_temporal_robustness,
    prepare_validation,
)


def make_dataset():
    """Construct a small chronological synthetic dataset."""
    rows = []

    for index in range(12):
        if index < 4:
            partition = "train"
            date = "2010-12-01"
        elif index < 8:
            partition = "validation"
            date = "2011-04-01"
        else:
            partition = "validation"
            date = "2011-05-01"

        rows.append({
            "Customer ID": 1000 + index,
            "ObservationDate": date,
            "partition": partition,
            "repeat_purchase_60d": index % 2,
            "recency_days": 5 + index,
            "frequency": 1 + index,
            "monetary": 20 + index * 10,
            "average_order_value": 10 + index,
            "avg_days_between_orders": 2 + index,
            "purchase_frequency_30d": 1 + index,
            "unique_products": 2 + index,
        })

    return pd.DataFrame(rows)


def test_expected_months():
    validation = prepare_validation(make_dataset())

    assert set(validation["month"]) == {
        "2011-04",
        "2011-05",
    }
    assert len(validation) == 8


def test_only_validation_rows_returned():
    validation = prepare_validation(make_dataset())

    assert validation["partition"].eq("validation").all()


def test_missing_month_rejected():
    dataset = make_dataset()
    dataset.loc[
        dataset["ObservationDate"].eq("2011-05-01"),
        "ObservationDate",
    ] = "2011-04-01"

    with pytest.raises(ValueError, match="Expected exactly"):
        prepare_validation(dataset)


def test_unexpected_validation_month_rejected():
    dataset = make_dataset()
    dataset.loc[
        dataset["ObservationDate"].eq("2011-05-01"),
        "ObservationDate",
    ] = "2011-06-01"

    with pytest.raises(ValueError, match="Expected exactly"):
        prepare_validation(dataset)


def test_duplicate_snapshot_rejected():
    dataset = make_dataset()

    dataset.loc[5, "Customer ID"] = dataset.loc[
        4, "Customer ID"
    ]

    with pytest.raises(ValueError, match="Duplicate"):
        prepare_validation(dataset)


def test_nonbinary_target_rejected():
    dataset = make_dataset()
    dataset.loc[4, "repeat_purchase_60d"] = 2

    with pytest.raises(ValueError, match="binary"):
        prepare_validation(dataset)


@pytest.mark.parametrize(
    "feature",
    [
        "recency_days",
        "frequency",
        "monetary",
    ],
)
def test_nonfinite_feature_rejected(feature):
    dataset = make_dataset()
    dataset.loc[4, feature] = np.nan

    with pytest.raises(ValueError, match="finite"):
        prepare_validation(dataset)


def test_missing_required_column_rejected():
    dataset = make_dataset().drop(columns=["frequency"])

    with pytest.raises(ValueError, match="Missing required"):
        prepare_validation(dataset)


def test_missing_snapshot_key_rejected():
    dataset = make_dataset()
    dataset.loc[4, "Customer ID"] = np.nan

    with pytest.raises(ValueError, match="Missing validation"):
        prepare_validation(dataset)


def test_single_class_month_rejected():
    dataset = make_dataset()

    dataset.loc[
        dataset["ObservationDate"].eq("2011-04-01"),
        "repeat_purchase_60d",
    ] = 0

    with pytest.raises(ValueError, match="Both target classes"):
        prepare_validation(dataset)


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1, np.nan, True, "0.5"],
)
def test_invalid_threshold_rejected_before_training(threshold):
    with pytest.raises(ValueError, match="Threshold"):
        analyze_temporal_robustness(
            make_dataset(),
            threshold=threshold,
        )


def test_predictions_use_validation_rows_only(monkeypatch):
    """Never generate predictions for train, test, or embargo rows."""
    from scripts import analyze_temporal_robustness as module

    dataset = make_dataset()

    # Include forbidden partitions in the input dataset.
    forbidden = dataset.iloc[:2].copy()
    forbidden["Customer ID"] = [9001, 9002]
    forbidden["partition"] = ["test", "embargo"]
    forbidden["ObservationDate"] = [
        "2011-08-01",
        "2011-09-01",
    ]

    dataset = pd.concat(
        [dataset, forbidden],
        ignore_index=True,
    )

    predicted_row_counts = []

    class FakeModel:
        classes_ = np.array([0, 1])

        def predict_proba(self, features):
            predicted_row_counts.append(len(features))

            assert len(features) == 8

            probabilities = np.full(
                len(features),
                0.6,
            )

            return np.column_stack(
                [1 - probabilities, probabilities]
            )

    def fake_trainer(frame):
        assert len(frame) == len(dataset)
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

    results = module.analyze_temporal_robustness(
        dataset
    )

    assert predicted_row_counts == [8, 8, 8]
    assert len(results) == 6
    assert set(results["month"]) == {
        "2011-04",
        "2011-05",
    }
    assert results["samples"].sum() == 24


def test_monthly_confusion_counts_reconcile(monkeypatch):
    """All confusion-matrix outcomes sum to monthly samples."""
    from scripts import analyze_temporal_robustness as module

    dataset = make_dataset()

    class FakeModel:
        classes_ = np.array([0, 1])

        def predict_proba(self, features):
            probabilities = np.array(
                [0.1, 0.9, 0.8, 0.2, 0.3, 0.7, 0.6, 0.4]
            )

            return np.column_stack(
                [1 - probabilities, probabilities]
            )

    def fake_trainer(frame):
        return FakeModel(), {}

    monkeypatch.setattr(
        module,
        "MODEL_TRAINERS",
        {"synthetic_model": fake_trainer},
    )

    results = module.analyze_temporal_robustness(
        dataset
    )

    assert len(results) == 2

    for _, row in results.iterrows():
        assert (
            row["tn"]
            + row["fp"]
            + row["fn"]
            + row["tp"]
            == row["samples"]
        )

        assert row["positives"] == row["tp"] + row["fn"]
        assert row["negatives"] == row["tn"] + row["fp"]

        assert row["average_precision"] >= 0
        assert row["average_precision"] <= 1
