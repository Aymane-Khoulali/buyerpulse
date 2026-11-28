"""Tests for BuyerPulse's exploratory historical features."""

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.experimental_features import (
    EXPERIMENTAL_FEATURE_COLUMNS,
    OUTPUT_COLUMNS,
    build_experimental_features,
)


def make_events():
    return pd.DataFrame({
        "Customer ID": [1, 1, 1, 1],
        "Invoice": ["A", "B", "C", "D"],
        "InvoiceDate": [
            "2011-01-01",
            "2011-01-11",
            "2011-01-31",
            "2011-02-01",
        ],
        "OrderValue": [100.0, 200.0, 300.0, 9999.0],
    })


def make_snapshots():
    return pd.DataFrame({
        "Customer ID": [1],
        "ObservationDate": ["2011-02-01"],
    })


def build(events=None, snapshots=None):
    if events is None:
        events = make_events()
    if snapshots is None:
        snapshots = make_snapshots()

    return build_experimental_features(events, snapshots)


def test_output_schema():
    result = build()

    assert result.columns.tolist() == OUTPUT_COLUMNS
    assert len(result) == 1
    assert len(EXPERIMENTAL_FEATURE_COLUMNS) == 3


def test_expected_historical_feature_values():
    row = build().iloc[0]

    assert row["monetary_90d"] == pytest.approx(600.0)
    assert row["customer_tenure_days"] == pytest.approx(31.0)
    assert row["std_days_between_orders"] == pytest.approx(
        np.sqrt(50.0)
    )


def test_purchase_exactly_at_cutoff_is_excluded():
    original = build()

    events = make_events()
    events.loc[
        events["Invoice"].eq("D"),
        "OrderValue",
    ] = 1_000_000.0

    changed = build(events)

    assert_frame_equal(original, changed)


def test_future_purchases_cannot_change_past_features():
    original = build()

    extra = pd.DataFrame({
        "Customer ID": [1],
        "Invoice": ["FUTURE"],
        "InvoiceDate": ["2011-04-15"],
        "OrderValue": [500_000.0],
    })

    modified = pd.concat(
        [make_events(), extra],
        ignore_index=True,
    )

    assert_frame_equal(original, build(modified))


def test_90_day_window_includes_lower_boundary():
    events = pd.DataFrame({
        "Customer ID": [1, 1, 1],
        "Invoice": ["A", "B", "C"],
        "InvoiceDate": [
            "2010-10-31",
            "2010-11-01",
            "2011-01-30",
        ],
        "OrderValue": [100.0, 200.0, 300.0],
    })

    snapshots = pd.DataFrame({
        "Customer ID": [1],
        "ObservationDate": ["2011-01-30"],
    })

    row = build(events, snapshots).iloc[0]

    # 2010-11-01 is exactly 90 days before 2011-01-30.
    # The January 30 purchase is at the cutoff and excluded.
    assert row["monetary_90d"] == pytest.approx(200.0)


def test_no_recent_purchases_give_zero_spending():
    events = pd.DataFrame({
        "Customer ID": [1],
        "Invoice": ["A"],
        "InvoiceDate": ["2010-01-01"],
        "OrderValue": [100.0],
    })

    row = build(events).iloc[0]

    assert row["monetary_90d"] == 0.0
    assert row["customer_tenure_days"] > 0


def test_single_purchase_has_zero_interval_spread():
    events = make_events().iloc[:1].copy()

    row = build(events).iloc[0]

    assert row["std_days_between_orders"] == 0.0


def test_two_purchases_have_zero_interval_spread():
    events = make_events().iloc[:2].copy()

    row = build(events).iloc[0]

    # One observed interval has no sample variance estimate.
    assert row["std_days_between_orders"] == 0.0


def test_interval_spread_uses_sample_standard_deviation():
    row = build().iloc[0]

    # Historical intervals: 10 days and 20 days.
    assert row["std_days_between_orders"] == pytest.approx(
        np.std([10.0, 20.0], ddof=1)
    )


def test_customers_have_independent_histories():
    events = pd.concat([
        make_events(),
        pd.DataFrame({
            "Customer ID": [2],
            "Invoice": ["X"],
            "InvoiceDate": ["2011-01-20"],
            "OrderValue": [75.0],
        }),
    ], ignore_index=True)

    snapshots = pd.DataFrame({
        "Customer ID": [1, 2],
        "ObservationDate": [
            "2011-02-01",
            "2011-02-01",
        ],
    })

    result = build(events, snapshots)

    first = result.loc[
        result["Customer ID"].eq(1)
    ].iloc[0]

    second = result.loc[
        result["Customer ID"].eq(2)
    ].iloc[0]

    assert first["monetary_90d"] == 600.0
    assert second["monetary_90d"] == 75.0
    assert second["std_days_between_orders"] == 0.0
    assert second["customer_tenure_days"] == 12.0


def test_multiple_snapshots_use_separate_cutoffs():
    snapshots = pd.DataFrame({
        "Customer ID": [1, 1],
        "ObservationDate": [
            "2011-02-01",
            "2011-03-01",
        ],
    })

    result = build(snapshots=snapshots)

    assert len(result) == 2
    assert result["monetary_90d"].tolist() == [
        600.0,
        10599.0,
    ]


def test_input_dataframes_are_not_modified():
    events = make_events()
    snapshots = make_snapshots()

    original_events = events.copy(deep=True)
    original_snapshots = snapshots.copy(deep=True)

    build(events, snapshots)

    assert_frame_equal(events, original_events)
    assert_frame_equal(snapshots, original_snapshots)


def test_rejects_duplicate_purchase_event_keys():
    events = pd.concat([
        make_events(),
        make_events().iloc[:1],
    ], ignore_index=True)

    with pytest.raises(ValueError, match="Duplicate"):
        build(events)


def test_rejects_duplicate_snapshot_keys():
    snapshots = pd.concat([
        make_snapshots(),
        make_snapshots(),
    ], ignore_index=True)

    with pytest.raises(ValueError, match="Duplicate"):
        build(snapshots=snapshots)


def test_rejects_missing_required_event_column():
    events = make_events().drop(columns=["OrderValue"])

    with pytest.raises(ValueError, match="Missing"):
        build(events)


def test_rejects_missing_required_snapshot_column():
    snapshots = make_snapshots().drop(
        columns=["ObservationDate"]
    )

    with pytest.raises(ValueError, match="Missing"):
        build(snapshots=snapshots)


@pytest.mark.parametrize("invalid_amount", [
    0.0,
    -10.0,
    np.nan,
    np.inf,
])
def test_rejects_invalid_order_values(invalid_amount):
    events = make_events()
    events.loc[0, "OrderValue"] = invalid_amount

    with pytest.raises(ValueError, match="OrderValue"):
        build(events)


def test_rejects_non_midnight_cutoff():
    snapshots = pd.DataFrame({
        "Customer ID": [1],
        "ObservationDate": ["2011-02-01 12:00:00"],
    })

    with pytest.raises(ValueError, match="midnight"):
        build(snapshots=snapshots)


def test_rejects_customer_without_historical_purchase():
    snapshots = pd.DataFrame({
        "Customer ID": [999],
        "ObservationDate": ["2011-02-01"],
    })

    with pytest.raises(ValueError, match="no historical purchase"):
        build(snapshots=snapshots)


def test_nonempty_snapshots_require_events():
    events = make_events().iloc[:0].copy()

    with pytest.raises(ValueError, match="cannot be empty"):
        build(events)


def test_empty_snapshots_return_empty_schema():
    snapshots = make_snapshots().iloc[:0].copy()

    result = build(snapshots=snapshots)

    assert result.empty
    assert result.columns.tolist() == OUTPUT_COLUMNS


def test_feature_values_are_finite_and_nonnegative():
    result = build()

    values = result[
        EXPERIMENTAL_FEATURE_COLUMNS
    ].to_numpy(dtype=float)

    assert np.isfinite(values).all()
    assert (values >= 0).all()
