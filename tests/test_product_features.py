
"""Tests for BuyerPulse historical product-diversity features."""

import pandas as pd
import pytest

from src.product_features import (
    PRODUCT_FEATURE_COLUMNS,
    build_historical_product_diversity,
)


def make_purchases(customers, dates, stock_codes):
    return pd.DataFrame({
        "Customer ID": customers,
        "InvoiceDate": pd.to_datetime(dates),
        "StockCode": stock_codes,
    })


def make_snapshots(customers, dates):
    return pd.DataFrame({
        "Customer ID": customers,
        "ObservationDate": pd.to_datetime(dates),
    })


def test_repeated_products_count_only_once():
    purchases = make_purchases(
        [12345, 12345, 12345, 12345],
        [
            "2010-03-01",
            "2010-03-05",
            "2010-03-10",
            "2010-03-20",
        ],
        [22423, 22423, "85123A", "85123A"],
    )
    snapshots = make_snapshots([12345], ["2010-04-01"])

    result = build_historical_product_diversity(
        purchases, snapshots
    )

    assert len(result) == 1
    assert result.iloc[0]["unique_products"] == 2


def test_integer_and_string_codes_are_same_product():
    purchases = make_purchases(
        [12345, 12345, 12345],
        ["2010-03-01", "2010-03-10", "2010-03-20"],
        [22423, "22423", "22423 "],
    )
    snapshots = make_snapshots([12345], ["2010-04-01"])

    result = build_historical_product_diversity(
        purchases, snapshots
    )

    assert result.iloc[0]["unique_products"] == 1


def test_purchase_at_cutoff_is_excluded():
    purchases = make_purchases(
        [12345, 12345, 12345],
        [
            "2010-03-20 10:00",
            "2010-04-01 00:00",
            "2010-04-01 00:01",
        ],
        ["A", "B", "C"],
    )
    snapshots = make_snapshots([12345], ["2010-04-01"])

    result = build_historical_product_diversity(
        purchases, snapshots
    )

    assert result.iloc[0]["unique_products"] == 1


def test_future_purchases_cannot_change_past_diversity():
    historical = make_purchases(
        [12345, 12345],
        ["2010-03-10", "2010-03-20"],
        ["A", "B"],
    )
    future = make_purchases(
        [12345, 12345],
        ["2010-04-01", "2010-05-01"],
        ["C", "D"],
    )
    snapshots = make_snapshots([12345], ["2010-04-01"])

    original = build_historical_product_diversity(
        historical, snapshots
    )
    extended = build_historical_product_diversity(
        pd.concat([historical, future], ignore_index=True),
        snapshots,
    )

    pd.testing.assert_frame_equal(original, extended)


def test_diversity_changes_across_snapshots():
    purchases = make_purchases(
        [12345, 12345, 12345, 12345],
        [
            "2010-03-10",
            "2010-04-10",
            "2010-05-10",
            "2010-05-20",
        ],
        ["A", "B", "B", "C"],
    )
    snapshots = make_snapshots(
        [12345, 12345, 12345],
        ["2010-04-01", "2010-05-01", "2010-06-01"],
    )

    result = build_historical_product_diversity(
        purchases, snapshots
    )

    assert result["unique_products"].tolist() == [1, 2, 3]


def test_customers_have_independent_product_histories():
    purchases = make_purchases(
        [12345, 67890, 12345, 67890],
        [
            "2010-03-01",
            "2010-03-05",
            "2010-03-10",
            "2010-03-15",
        ],
        ["A", "A", "B", "A"],
    )
    snapshots = make_snapshots(
        [12345, 67890],
        ["2010-04-01", "2010-04-01"],
    )

    result = build_historical_product_diversity(
        purchases, snapshots
    )

    customer_a = result.loc[
        result["Customer ID"] == 12345
    ].iloc[0]
    customer_b = result.loc[
        result["Customer ID"] == 67890
    ].iloc[0]

    assert customer_a["unique_products"] == 2
    assert customer_b["unique_products"] == 1


def test_manual_m_code_is_retained():
    purchases = make_purchases(
        [12345, 12345, 12345],
        ["2010-03-01", "2010-03-10", "2010-03-20"],
        ["A", "M", "M"],
    )
    snapshots = make_snapshots([12345], ["2010-04-01"])

    result = build_historical_product_diversity(
        purchases, snapshots
    )

    # M is provisionally retained as one distinct identifier.
    assert result.iloc[0]["unique_products"] == 2


def test_duplicate_snapshot_keys_are_rejected():
    purchases = make_purchases(
        [12345],
        ["2010-03-01"],
        ["A"],
    )
    snapshots = make_snapshots(
        [12345, 12345],
        ["2010-04-01", "2010-04-01"],
    )

    with pytest.raises(
        ValueError, match="Duplicate customer-snapshot"
    ):
        build_historical_product_diversity(
            purchases, snapshots
        )


@pytest.mark.parametrize("invalid_code", [None, " ", ""])
def test_missing_or_blank_stockcodes_are_rejected(invalid_code):
    purchases = make_purchases(
        [12345],
        ["2010-03-01"],
        [invalid_code],
    )
    snapshots = make_snapshots([12345], ["2010-04-01"])

    with pytest.raises(
        ValueError, match="missing or blank StockCodes"
    ):
        build_historical_product_diversity(
            purchases, snapshots
        )


def test_product_diversity_preserves_inputs_and_columns():
    purchases = make_purchases(
        [12345, 12345],
        ["2010-03-01", "2010-03-20"],
        [22423, " M "],
    )
    snapshots = make_snapshots([12345], ["2010-04-01"])

    original_purchases = purchases.copy(deep=True)
    original_snapshots = snapshots.copy(deep=True)

    result = build_historical_product_diversity(
        purchases, snapshots
    )

    pd.testing.assert_frame_equal(
        purchases, original_purchases
    )
    pd.testing.assert_frame_equal(
        snapshots, original_snapshots
    )

    assert result.columns.tolist() == PRODUCT_FEATURE_COLUMNS
    assert result.iloc[0]["unique_products"] == 2
