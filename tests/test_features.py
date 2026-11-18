
"""Tests for BuyerPulse purchase events and historical RFM features."""

import pandas as pd
import pytest

from src.features import (
    build_purchase_events,
    build_historical_rfm,
)


def make_purchases(
    invoices,
    dates,
    quantities,
    prices,
    customers=None,
):
    n = len(invoices)

    return pd.DataFrame({
        "Customer ID": customers if customers is not None else [12345] * n,
        "Invoice": invoices,
        "InvoiceDate": pd.to_datetime(dates),
        "Quantity": quantities,
        "Price": prices,
    })


def make_events(customers, invoices, dates, values):
    return pd.DataFrame({
        "Customer ID": customers,
        "Invoice": invoices,
        "InvoiceDate": pd.to_datetime(dates),
        "OrderValue": values,
    })


def make_snapshots(customers, dates):
    return pd.DataFrame({
        "Customer ID": customers,
        "ObservationDate": pd.to_datetime(dates),
    })


# -------------------------------------------------
# PURCHASE-EVENT AGGREGATION — EXISTING 11 TESTS
# -------------------------------------------------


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


# -------------------------------------------------
# HISTORICAL RFM — EXISTING 8 TESTS
# -------------------------------------------------


def test_rfm_calculates_correct_values():
    events = make_events(
        [12345, 12345, 12345],
        ["A1", "A2", "A3"],
        [
            "2010-03-01 00:00",
            "2010-03-20 00:00",
            "2010-04-05 00:00",
        ],
        [30.0, 50.0, 40.0],
    )

    snapshots = make_snapshots(
        [12345],
        ["2010-04-01"],
    )

    result = build_historical_rfm(events, snapshots)
    row = result.iloc[0]

    assert len(result) == 1
    assert row["recency_days"] == pytest.approx(12.0)
    assert row["frequency"] == 2
    assert row["monetary"] == pytest.approx(80.0)
    assert row["average_order_value"] == pytest.approx(40.0)


def test_rfm_excludes_purchase_exactly_at_cutoff():
    events = make_events(
        [12345, 12345],
        ["A1", "A2"],
        ["2010-03-20 00:00", "2010-04-01 00:00"],
        [30.0, 100.0],
    )

    snapshots = make_snapshots(
        [12345],
        ["2010-04-01"],
    )

    result = build_historical_rfm(events, snapshots)

    assert result.iloc[0]["frequency"] == 1
    assert result.iloc[0]["monetary"] == pytest.approx(30.0)


def test_rfm_future_transactions_cannot_change_past_features():
    past = make_events(
        [12345],
        ["A1"],
        ["2010-03-20"],
        [30.0],
    )

    future = make_events(
        [12345],
        ["A2"],
        ["2010-05-15"],
        [99999.0],
    )

    snapshots = make_snapshots(
        [12345],
        ["2010-04-01"],
    )

    original = build_historical_rfm(past, snapshots)

    extended = build_historical_rfm(
        pd.concat([past, future], ignore_index=True),
        snapshots,
    )

    pd.testing.assert_frame_equal(original, extended)


def test_rfm_different_snapshots_have_different_histories():
    events = make_events(
        [12345, 12345],
        ["A1", "A2"],
        ["2010-03-20", "2010-04-15"],
        [20.0, 40.0],
    )

    snapshots = make_snapshots(
        [12345, 12345],
        ["2010-04-01", "2010-05-01"],
    )

    result = build_historical_rfm(events, snapshots)

    assert result["frequency"].tolist() == [1, 2]
    assert result["monetary"].tolist() == pytest.approx(
        [20.0, 60.0]
    )


def test_rfm_customers_remain_independent():
    events = make_events(
        [12345, 67890, 12345],
        ["A1", "B1", "A2"],
        ["2010-03-01", "2010-03-15", "2010-03-20"],
        [20.0, 90.0, 30.0],
    )

    snapshots = make_snapshots(
        [12345, 67890],
        ["2010-04-01", "2010-04-01"],
    )

    result = build_historical_rfm(events, snapshots)

    first = result.loc[result["Customer ID"] == 12345].iloc[0]
    second = result.loc[result["Customer ID"] == 67890].iloc[0]

    assert first["frequency"] == 2
    assert first["monetary"] == pytest.approx(50.0)
    assert second["frequency"] == 1
    assert second["monetary"] == pytest.approx(90.0)


def test_rfm_rejects_duplicate_snapshot_keys():
    events = make_events(
        [12345],
        ["A1"],
        ["2010-03-01"],
        [20.0],
    )

    snapshots = make_snapshots(
        [12345, 12345],
        ["2010-04-01", "2010-04-01"],
    )

    with pytest.raises(ValueError, match="Duplicate customer-snapshot"):
        build_historical_rfm(events, snapshots)


def test_rfm_rejects_customers_without_history():
    events = make_events(
        [12345],
        ["A1"],
        ["2010-04-05"],
        [20.0],
    )

    snapshots = make_snapshots(
        [12345],
        ["2010-04-01"],
    )

    with pytest.raises(ValueError, match="no historical purchase"):
        build_historical_rfm(events, snapshots)


def test_rfm_preserves_inputs():
    events = make_events(
        [12345],
        ["A1"],
        ["2010-03-20"],
        [20.0],
    )

    snapshots = make_snapshots(
        [12345],
        ["2010-04-01"],
    )

    original_events = events.copy(deep=True)
    original_snapshots = snapshots.copy(deep=True)

    build_historical_rfm(events, snapshots)

    pd.testing.assert_frame_equal(events, original_events)
    pd.testing.assert_frame_equal(
        snapshots,
        original_snapshots,
    )


# -------------------------------------------------
# PURCHASE-BEHAVIOR FEATURES — NEW 8 TESTS
# -------------------------------------------------


def test_behavior_average_days_between_orders():
    events = make_events(
        [12345, 12345, 12345],
        ["A1", "A2", "A3"],
        [
            "2010-03-01 00:00",
            "2010-03-11 00:00",
            "2010-03-31 00:00",
        ],
        [10.0, 20.0, 30.0],
    )

    snapshots = make_snapshots(
        [12345],
        ["2010-04-01"],
    )

    result = build_historical_rfm(events, snapshots)
    row = result.iloc[0]

    # Intervals: 10 days, 20 days.
    assert row["avg_days_between_orders"] == pytest.approx(15.0)
    assert row["purchase_frequency_30d"] == 2


def test_behavior_single_order_has_zero_average_interval():
    events = make_events(
        [12345],
        ["A1"],
        ["2010-03-20"],
        [50.0],
    )

    snapshots = make_snapshots(
        [12345],
        ["2010-04-01"],
    )

    result = build_historical_rfm(events, snapshots)
    row = result.iloc[0]

    assert row["frequency"] == 1
    assert row["avg_days_between_orders"] == pytest.approx(0.0)
    assert row["purchase_frequency_30d"] == 1


def test_behavior_30_day_window_boundaries():
    events = make_events(
        [12345, 12345, 12345, 12345],
        ["A1", "A2", "A3", "A4"],
        [
            "2010-03-01 00:00",
            "2010-03-02 00:00",
            "2010-03-31 23:59",
            "2010-04-01 00:00",
        ],
        [10.0, 20.0, 30.0, 40.0],
    )

    snapshots = make_snapshots(
        [12345],
        ["2010-04-01 00:00"],
    )

    result = build_historical_rfm(events, snapshots)
    row = result.iloc[0]

    # 30-day window starts at March 2, 00:00.
    # March 1 is excluded; March 2 and March 31 are included.
    # April 1 at midnight is excluded.
    assert row["frequency"] == 3
    assert row["purchase_frequency_30d"] == 2
    assert row["monetary"] == pytest.approx(60.0)


def test_behavior_no_recent_purchases_returns_zero():
    events = make_events(
        [12345, 12345],
        ["A1", "A2"],
        ["2010-01-01", "2010-02-01"],
        [10.0, 20.0],
    )

    snapshots = make_snapshots(
        [12345],
        ["2010-04-01"],
    )

    result = build_historical_rfm(events, snapshots)
    row = result.iloc[0]

    assert row["frequency"] == 2
    assert row["purchase_frequency_30d"] == 0
    assert row["avg_days_between_orders"] == pytest.approx(31.0)


def test_behavior_simultaneous_orders_have_zero_day_gap():
    events = make_events(
        [12345, 12345, 12345],
        ["A1", "A2", "A3"],
        [
            "2010-03-10 10:00",
            "2010-03-10 10:00",
            "2010-03-20 10:00",
        ],
        [10.0, 20.0, 30.0],
    )

    snapshots = make_snapshots(
        [12345],
        ["2010-04-01"],
    )

    result = build_historical_rfm(events, snapshots)
    row = result.iloc[0]

    # Intervals: 0 days, 10 days.
    assert row["avg_days_between_orders"] == pytest.approx(5.0)
    assert row["purchase_frequency_30d"] == 3


def test_behavior_future_events_do_not_change_past_features():
    historical = make_events(
        [12345, 12345],
        ["A1", "A2"],
        ["2010-03-10", "2010-03-20"],
        [10.0, 20.0],
    )

    future = make_events(
        [12345, 12345],
        ["A3", "A4"],
        ["2010-04-01 00:00", "2010-05-01 00:00"],
        [5000.0, 6000.0],
    )

    snapshots = make_snapshots(
        [12345],
        ["2010-04-01"],
    )

    original = build_historical_rfm(
        historical,
        snapshots,
    )

    extended = build_historical_rfm(
        pd.concat([historical, future], ignore_index=True),
        snapshots,
    )

    pd.testing.assert_frame_equal(original, extended)


def test_behavior_features_update_across_snapshots():
    events = make_events(
        [12345, 12345, 12345],
        ["A1", "A2", "A3"],
        [
            "2010-03-20",
            "2010-04-20",
            "2010-05-20",
        ],
        [10.0, 20.0, 30.0],
    )

    snapshots = make_snapshots(
        [12345, 12345, 12345],
        [
            "2010-04-01",
            "2010-05-01",
            "2010-06-01",
        ],
    )

    result = build_historical_rfm(events, snapshots)

    assert result["frequency"].tolist() == [1, 2, 3]
    assert result["purchase_frequency_30d"].tolist() == [1, 1, 1]

    assert result["avg_days_between_orders"].tolist() == pytest.approx(
        [0.0, 31.0, 30.5]
    )


def test_behavior_features_are_customer_specific():
    events = make_events(
        [12345, 67890, 12345, 67890],
        ["A1", "B1", "A2", "B2"],
        [
            "2010-03-01",
            "2010-01-01",
            "2010-03-21",
            "2010-03-01",
        ],
        [10.0, 50.0, 20.0, 60.0],
    )

    snapshots = make_snapshots(
        [12345, 67890],
        ["2010-04-01", "2010-04-01"],
    )

    result = build_historical_rfm(events, snapshots)

    customer_a = result.loc[
        result["Customer ID"] == 12345
    ].iloc[0]

    customer_b = result.loc[
        result["Customer ID"] == 67890
    ].iloc[0]

    assert customer_a["avg_days_between_orders"] == pytest.approx(20.0)
    assert customer_a["purchase_frequency_30d"] == 1

    assert customer_b["avg_days_between_orders"] == pytest.approx(59.0)
    assert customer_b["purchase_frequency_30d"] == 0
