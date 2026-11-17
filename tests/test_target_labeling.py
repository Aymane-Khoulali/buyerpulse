"""Tests for BuyerPulse temporal target labeling."""

import pandas as pd
import pytest

from src.target_labeling import (
    CUSTOMER_KEY,
    SNAPSHOT_KEY,
    TARGET_KEY,
    monthly_observation_schedule,
    assign_temporal_partition,
    generate_target_labels,
)


CUTOFF = pd.Timestamp("2010-04-01 00:00:00")
DATA_END = pd.Timestamp("2010-07-01 00:00:00")


def make_transactions(rows):
    """Create synthetic qualifying purchase transactions."""
    return pd.DataFrame(
        rows,
        columns=["Customer ID", "InvoiceDate", "Invoice"],
    ).assign(
        InvoiceDate=lambda df: pd.to_datetime(df["InvoiceDate"], format="mixed")
    )


def make_labels(
    transactions,
    dates=None,
    data_end=DATA_END,
):
    """Generate labels with consistent test defaults."""
    if dates is None:
        dates = [CUTOFF]

    return generate_target_labels(
        transactions,
        observation_dates=dates,
        data_end=data_end,
        horizon_days=60,
    )


def test_repeat_purchase_within_60_days():
    """A returning historical customer receives label 1."""
    transactions = make_transactions([
        (101, "2010-03-10", "A1"),
        (101, "2010-04-20", "A2"),
    ])

    result = make_labels(transactions)

    assert len(result) == 1
    assert result[TARGET_KEY].tolist() == [1]


def test_customer_without_repeat_purchase():
    """A historical customer with no return receives label 0."""
    transactions = make_transactions([
        (101, "2010-03-10", "A1"),
    ])

    result = make_labels(transactions)

    assert len(result) == 1
    assert result[TARGET_KEY].tolist() == [0]


def test_purchase_exactly_at_cutoff_counts_as_future():
    """A purchase at midnight belongs to the future window."""
    transactions = make_transactions([
        (101, "2010-03-10", "A1"),
        (101, "2010-04-01 00:00:00", "A2"),
    ])

    result = make_labels(transactions)

    assert result[TARGET_KEY].tolist() == [1]


def test_cutoff_purchase_does_not_establish_history():
    """A customer first seen exactly at cutoff is ineligible."""
    transactions = make_transactions([
        (101, "2010-04-01 00:00:00", "A1"),
        (101, "2010-04-15", "A2"),
    ])

    result = make_labels(transactions)

    assert result.empty


def test_purchase_just_before_cutoff_is_historical():
    """A transaction immediately before cutoff establishes history."""
    transactions = make_transactions([
        (101, "2010-03-31 23:59:59", "A1"),
        (101, "2010-04-02", "A2"),
    ])

    result = make_labels(transactions)

    assert len(result) == 1
    assert result[TARGET_KEY].tolist() == [1]


def test_purchase_exactly_60_days_later_is_excluded():
    """The 60-day endpoint is exclusive."""
    transactions = make_transactions([
        (101, "2010-03-10", "A1"),
        (101, "2010-05-31 00:00:00", "A2"),
    ])

    result = make_labels(transactions)

    assert result[TARGET_KEY].tolist() == [0]


def test_purchase_just_before_horizon_end_counts():
    """A purchase immediately before the endpoint is included."""
    transactions = make_transactions([
        (101, "2010-03-10", "A1"),
        (101, "2010-05-30 23:59:59", "A2"),
    ])

    result = make_labels(transactions)

    assert result[TARGET_KEY].tolist() == [1]


def test_purchase_beyond_60_days_is_excluded():
    """A purchase after the horizon does not create a positive."""
    transactions = make_transactions([
        (101, "2010-03-10", "A1"),
        (101, "2010-06-01", "A2"),
    ])

    result = make_labels(transactions)

    assert result[TARGET_KEY].tolist() == [0]


def test_customer_without_historical_purchase_excluded():
    """Future-only customers are not eligible at the cutoff."""
    transactions = make_transactions([
        (101, "2010-03-15", "A1"),
        (102, "2010-04-15", "B1"),
    ])

    result = make_labels(transactions)

    assert result[CUSTOMER_KEY].tolist() == [101]
    assert result[TARGET_KEY].tolist() == [0]


def test_multiple_invoice_lines_generate_single_snapshot():
    """Multiple lines for the same invoice cannot duplicate a label."""
    transactions = make_transactions([
        (101, "2010-03-10", "A1"),
        (101, "2010-03-10", "A1"),
        (101, "2010-04-20", "A2"),
        (101, "2010-04-20", "A2"),
    ])

    result = make_labels(transactions)

    assert len(result) == 1
    assert result[TARGET_KEY].tolist() == [1]
    assert not result.duplicated(
        [CUSTOMER_KEY, SNAPSHOT_KEY]
    ).any()


def test_multiple_snapshots_for_same_customer():
    """A customer may appear at different observation dates."""
    transactions = make_transactions([
        (101, "2010-03-10", "A1"),
        (101, "2010-04-15", "A2"),
        (101, "2010-05-20", "A3"),
    ])

    result = make_labels(
        transactions,
        dates=["2010-04-01", "2010-05-01"],
    )

    assert len(result) == 2
    assert result[SNAPSHOT_KEY].tolist() == [
        pd.Timestamp("2010-04-01"),
        pd.Timestamp("2010-05-01"),
    ]
    assert result[TARGET_KEY].tolist() == [1, 1]
    assert not result.duplicated(
        [CUSTOMER_KEY, SNAPSHOT_KEY]
    ).any()


def test_missing_customer_identifier_rejected():
    """Uncleaned records with missing customers are rejected."""
    transactions = make_transactions([
        (None, "2010-03-10", "A1"),
        (101, "2010-03-15", "A2"),
    ])

    with pytest.raises(ValueError, match="missing Customer IDs"):
        make_labels(transactions)


def test_insufficient_future_coverage():
    """Incomplete future windows must not create negative labels."""
    transactions = make_transactions([
        (101, "2010-03-10", "A1"),
    ])

    result = make_labels(
        transactions,
        data_end="2010-05-15",
    )

    assert result.empty


def test_exact_future_coverage_boundary():
    """A window ending exactly at data_end is allowed."""
    transactions = make_transactions([
        (101, "2010-03-10", "A1"),
    ])

    result = make_labels(
        transactions,
        data_end="2010-05-31 00:00:00",
    )

    assert len(result) == 1
    assert result[TARGET_KEY].tolist() == [0]


def test_duplicate_observation_dates_rejected():
    """Repeated observation dates must not duplicate snapshot keys."""
    transactions = make_transactions([
        (101, "2010-03-10", "A1"),
    ])

    with pytest.raises(
        ValueError,
        match="Duplicate observation dates",
    ):
        make_labels(
            transactions,
            dates=["2010-04-01", "2010-04-01"],
        )


def test_monthly_observation_schedule():
    """The proposed schedule contains 19 monthly cutoffs."""
    dates = monthly_observation_schedule()

    assert len(dates) == 19
    assert dates[0] == pd.Timestamp("2010-04-01")
    assert dates[-1] == pd.Timestamp("2011-10-01")
    assert all(date.day == 1 for date in dates)
    assert all(
        date.hour == 0 and date.minute == 0
        for date in dates
    )


@pytest.mark.parametrize(
    ("date", "expected"),
    [
        ("2010-04-01", "train"),
        ("2011-01-01", "train"),
        ("2011-02-01", "embargo"),
        ("2011-03-01", "embargo"),
        ("2011-04-01", "validation"),
        ("2011-05-01", "validation"),
        ("2011-06-01", "embargo"),
        ("2011-07-01", "embargo"),
        ("2011-08-01", "test"),
        ("2011-10-01", "test"),
    ],
)
def test_chronological_partition_assignment(date, expected):
    """Monthly snapshots receive the documented partition."""
    assert assign_temporal_partition(date) == expected


def test_partition_outside_design_rejected():
    """Unknown observation periods must not be assigned arbitrarily."""
    with pytest.raises(ValueError):
        assign_temporal_partition("2012-01-01")


def test_target_output_schema():
    """Output must match the shared feature-label join interface."""
    transactions = make_transactions([
        (101, "2010-03-10", "A1"),
        (101, "2010-04-10", "A2"),
    ])

    result = make_labels(transactions)

    assert result.columns.tolist() == [
        "Customer ID",
        "ObservationDate",
        "repeat_purchase_60d",
        "partition",
    ]

    assert set(result[TARGET_KEY].unique()).issubset({0, 1})
    assert not result.duplicated(
        ["Customer ID", "ObservationDate"]
    ).any()
