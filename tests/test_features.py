"""Tests for BuyerPulse purchase-event aggregation."""

import pandas as pd
import pytest

from src.features import build_purchase_events


def make_purchases(
    invoices,
    dates,
    quantities,
    prices,
    customers=None,
):
    n = len(invoices)

    return pd.DataFrame({
        "Customer ID": customers or [12345] * n,
        "Invoice": invoices,
        "InvoiceDate": pd.to_datetime(dates),
        "Quantity": quantities,
        "Price": prices,
    })


def test_multiple_lines_become_one_purchase_event():
    purchases = make_purchases(
        ["50001", "50001", "50002"],
        [
            "2010-04-02 10:00",
            "2010-04-02 10:00",
            "2010-04-05 12:00",
        ],
        [2, 1, 3],
        [10.0, 15.0, 5.0],
    )

    events = build_purchase_events(purchases)

    assert len(events) == 2

    first = events.loc[events["Invoice"] == "50001"].iloc[0]

    assert first["LineCount"] == 2
    assert first["OrderValue"] == pytest.approx(35.0)


def test_identical_lines_are_preserved():
    purchases = make_purchases(
        ["50001", "50001"],
        ["2010-04-02 10:00"] * 2,
        [2, 2],
        [10.0, 10.0],
    )

    events = build_purchase_events(purchases)

    assert len(events) == 1
    assert events.iloc[0]["LineCount"] == 2
    assert events.iloc[0]["OrderValue"] == pytest.approx(40.0)


def test_input_dataframe_is_not_modified():
    purchases = make_purchases(
        ["50001"],
        ["2010-04-02 10:00"],
        [2],
        [10.0],
    )

    original = purchases.copy(deep=True)

    build_purchase_events(purchases)

    pd.testing.assert_frame_equal(purchases, original)


def test_one_minute_difference_uses_earliest_timestamp():
    purchases = make_purchases(
        ["50001", "50001"],
        ["2010-04-02 10:01", "2010-04-02 10:00"],
        [1, 2],
        [10.0, 20.0],
    )

    events = build_purchase_events(purchases)

    assert len(events) == 1
    assert events.iloc[0]["InvoiceDate"] == pd.Timestamp(
        "2010-04-02 10:00"
    )
    assert events.iloc[0]["OrderValue"] == pytest.approx(50.0)


def test_two_minute_difference_is_accepted():
    purchases = make_purchases(
        ["50001", "50001"],
        ["2010-04-02 10:00", "2010-04-02 10:02"],
        [1, 1],
        [10.0, 20.0],
    )

    events = build_purchase_events(purchases)

    assert len(events) == 1
    assert events.iloc[0]["InvoiceDate"] == pd.Timestamp(
        "2010-04-02 10:00"
    )


def test_larger_timestamp_difference_is_rejected():
    purchases = make_purchases(
        ["50001", "50001"],
        ["2010-04-02 10:00", "2010-04-02 10:03"],
        [1, 1],
        [10.0, 20.0],
    )

    with pytest.raises(ValueError, match="timestamp discrepancies"):
        build_purchase_events(purchases)


def test_cross_date_timestamp_difference_is_rejected():
    purchases = make_purchases(
        ["50001", "50001"],
        ["2010-04-02 23:59", "2010-04-03 00:00"],
        [1, 1],
        [10.0, 20.0],
    )

    with pytest.raises(ValueError, match="timestamp discrepancies"):
        build_purchase_events(purchases)


def test_missing_required_columns_are_rejected():
    purchases = pd.DataFrame({
        "Customer ID": [12345],
        "Invoice": ["50001"],
    })

    with pytest.raises(ValueError, match="Missing required columns"):
        build_purchase_events(purchases)


def test_missing_invoice_is_rejected():
    purchases = make_purchases(
        [None],
        ["2010-04-02 10:00"],
        [1],
        [10.0],
    )

    with pytest.raises(ValueError, match="missing invoice IDs"):
        build_purchase_events(purchases)


def test_different_customers_same_invoice_are_separate_events():
    purchases = make_purchases(
        ["50001", "50001"],
        ["2010-04-02 10:00"] * 2,
        [1, 1],
        [10.0, 20.0],
        customers=[12345, 67890],
    )

    events = build_purchase_events(purchases)

    assert len(events) == 2


def test_empty_dataframe_returns_expected_columns():
    purchases = pd.DataFrame(
        columns=[
            "Customer ID",
            "Invoice",
            "InvoiceDate",
            "Quantity",
            "Price",
        ]
    )

    events = build_purchase_events(purchases)

    assert events.empty
    assert events.columns.tolist() == [
        "Customer ID",
        "Invoice",
        "InvoiceDate",
        "LineCount",
        "OrderValue",
    ]
