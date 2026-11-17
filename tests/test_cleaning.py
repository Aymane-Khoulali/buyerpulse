"""Unit tests for BuyerPulse data cleaning."""

import pandas as pd

from src.cleaning import (
    identify_valid_purchases,
    calculate_cleaning_audit,
    remove_cross_year_overlap,
    filter_valid_purchases,
)


def test_valid_paid_purchase():
    """A normal paid purchase should be accepted."""
    df = pd.DataFrame({
        "Invoice": ["50001"],
        "Customer ID": [12345],
        "Quantity": [2],
        "Price": [10.0],
    })

    result = identify_valid_purchases(df)

    assert result.tolist() == [True]


def test_cancelled_invoice():
    """Canceled invoices should be excluded."""
    df = pd.DataFrame({
        "Invoice": ["C50002"],
        "Customer ID": [12345],
        "Quantity": [1],
        "Price": [10.0],
    })

    result = identify_valid_purchases(df)

    assert result.tolist() == [False]


def test_missing_customer_id():
    """Purchases with missing customer IDs should be excluded."""
    df = pd.DataFrame({
        "Invoice": ["50003"],
        "Customer ID": [None],
        "Quantity": [1],
        "Price": [15.0],
    })

    result = identify_valid_purchases(df)

    assert result.tolist() == [False]


def test_zero_price():
    """Free items should not count as paid purchases."""
    df = pd.DataFrame({
        "Invoice": ["50004"],
        "Customer ID": [12346],
        "Quantity": [2],
        "Price": [0.0],
    })

    result = identify_valid_purchases(df)

    assert result.tolist() == [False]


def test_negative_quantity():
    """Negative quantities should be excluded."""
    df = pd.DataFrame({
        "Invoice": ["50005"],
        "Customer ID": [12347],
        "Quantity": [-2],
        "Price": [8.0],
    })

    result = identify_valid_purchases(df)

    assert result.tolist() == [False]


def test_mixed_paid_free_invoice():
    """Paid lines survive even when the same invoice has free lines."""
    df = pd.DataFrame({
        "Invoice": ["60001", "60001"],
        "Customer ID": [12348, 12348],
        "Quantity": [1, 1],
        "Price": [20.0, 0.0],
    })

    result = identify_valid_purchases(df)

    assert result.tolist() == [True, False]


def test_zero_price_only_invoice():
    """An invoice containing only free items has no paid purchases."""
    df = pd.DataFrame({
        "Invoice": ["60002", "60002"],
        "Customer ID": [12349, 12349],
        "Quantity": [1, 2],
        "Price": [0.0, 0.0],
    })

    result = identify_valid_purchases(df)

    assert result.tolist() == [False, False]

def test_negative_price():
    """Negative prices must not count as paid purchases."""
    df = pd.DataFrame({
        "Invoice": ["70001"],
        "Customer ID": [12345],
        "Quantity": [1],
        "Price": [-5.0],
    })

    result = identify_valid_purchases(df)

    assert result.tolist() == [False]


def test_zero_quantity():
    """Zero quantities must be excluded."""
    df = pd.DataFrame({
        "Invoice": ["70002"],
        "Customer ID": [12345],
        "Quantity": [0],
        "Price": [10.0],
    })

    result = identify_valid_purchases(df)

    assert result.tolist() == [False]


def test_missing_description():
    """Missing descriptions alone should not invalidate purchases."""
    df = pd.DataFrame({
        "Invoice": ["70003"],
        "Customer ID": [12345],
        "Quantity": [2],
        "Price": [10.0],
        "Description": [None],
    })

    result = identify_valid_purchases(df)

    assert result.tolist() == [True]


def test_missing_invoice():
    """A missing invoice identifier must not qualify as a purchase."""
    df = pd.DataFrame({
        "Invoice": [None],
        "Customer ID": [12345],
        "Quantity": [2],
        "Price": [10.0],
    })

    result = identify_valid_purchases(df)

    assert result.tolist() == [False]


def test_cleaning_audit_counts():
    """Audit counts should correctly identify all anomalies."""
    df = pd.DataFrame({
        "Invoice": [
            "50001", "C50002", "50003",
            "50004", "50005", None
        ],
        "Customer ID": [
            12345, 12345, None,
            12346, 12347, 12348
        ],
        "Quantity": [2, -1, 1, 1, 0, 1],
        "Price": [10.0, 10.0, 5.0, 0.0, 8.0, 7.0],
        "Description": [
            "Mug", "Return", "Book",
            None, "Candle", "Pen"
        ],
    })

    audit = calculate_cleaning_audit(df)

    assert audit["total_rows"] == 6
    assert audit["missing_invoice_rows"] == 1
    assert audit["missing_customer_id_rows"] == 1
    assert audit["cancelled_invoice_rows"] == 1
    assert audit["non_positive_quantity_rows"] == 2
    assert audit["non_positive_price_rows"] == 1
    assert audit["missing_description_rows"] == 1
    assert audit["valid_purchase_rows"] == 1
    assert audit["invalid_rows"] == 5


def test_overlapping_anomalies_not_double_counted():
    """One row violating multiple rules counts as one invalid row."""
    df = pd.DataFrame({
        "Invoice": ["C60001", "60002"],
        "Customer ID": [None, 12345],
        "Quantity": [-2, 1],
        "Price": [0.0, 15.0],
    })

    audit = calculate_cleaning_audit(df)

    assert audit["total_rows"] == 2
    assert audit["missing_customer_id_rows"] == 1
    assert audit["cancelled_invoice_rows"] == 1
    assert audit["non_positive_quantity_rows"] == 1
    assert audit["non_positive_price_rows"] == 1

    # The first row violates four rules,
    # but it is still only one excluded transaction.
    assert audit["invalid_rows"] == 1
    assert audit["valid_purchase_rows"] == 1


def test_audit_without_description_column():
    """The audit supports minimal transaction DataFrames."""
    df = pd.DataFrame({
        "Invoice": ["70001"],
        "Customer ID": [12345],
        "Quantity": [1],
        "Price": [10.0],
    })

    audit = calculate_cleaning_audit(df)

    assert audit["total_rows"] == 1
    assert audit["valid_purchase_rows"] == 1
    assert audit["invalid_rows"] == 0
    assert "missing_description_rows" not in audit


def test_cross_year_overlap_removal():
    """Remove second-sheet overlap while retaining first-sheet rows."""
    first = pd.DataFrame({
        "Invoice": ["A1", "A2"],
        "InvoiceDate": pd.to_datetime([
            "2010-12-01 10:00",
            "2010-12-05 12:00",
        ]),
    })

    second = pd.DataFrame({
        "Invoice": ["A1", "A2", "B1"],
        "InvoiceDate": pd.to_datetime([
            "2010-12-01 10:00",
            "2010-12-05 12:00",
            "2010-12-15 09:00",
        ]),
    })

    result, audit = remove_cross_year_overlap(first, second)

    assert result["Invoice"].tolist() == ["A1", "A2", "B1"]
    assert audit["original_rows"] == 5
    assert audit["cross_year_overlap_removed"] == 2
    assert audit["rows_after_overlap_removal"] == 3


def test_overlap_date_boundaries():
    """Verify inclusive start and exclusive end of overlap window."""
    first = pd.DataFrame({
        "Invoice": [],
        "InvoiceDate": pd.to_datetime([]),
    })

    second = pd.DataFrame({
        "Invoice": ["BEFORE", "START", "LAST", "AFTER"],
        "InvoiceDate": pd.to_datetime([
            "2010-11-30 23:59:59",
            "2010-12-01 00:00:00",
            "2010-12-09 23:59:59",
            "2010-12-10 00:00:00",
        ]),
    })

    result, audit = remove_cross_year_overlap(first, second)

    assert result["Invoice"].tolist() == ["BEFORE", "AFTER"]
    assert audit["cross_year_overlap_removed"] == 2


def test_within_year_duplicates_preserved():
    """Identical first-sheet rows must remain untouched."""
    first = pd.DataFrame({
        "Invoice": ["A1", "A1"],
        "InvoiceDate": pd.to_datetime([
            "2010-12-03 10:00",
            "2010-12-03 10:00",
        ]),
    })

    second = pd.DataFrame({
        "Invoice": ["A1"],
        "InvoiceDate": pd.to_datetime([
            "2010-12-03 10:00",
        ]),
    })

    result, audit = remove_cross_year_overlap(first, second)

    assert len(result) == 2
    assert result["Invoice"].tolist() == ["A1", "A1"]
    assert audit["cross_year_overlap_removed"] == 1


def test_no_overlap_rows():
    """Leave both worksheets unchanged when there is no overlap."""
    first = pd.DataFrame({
        "Invoice": ["A1"],
        "InvoiceDate": pd.to_datetime(["2010-11-15"]),
    })

    second = pd.DataFrame({
        "Invoice": ["B1"],
        "InvoiceDate": pd.to_datetime(["2011-01-15"]),
    })

    result, audit = remove_cross_year_overlap(first, second)

    assert result["Invoice"].tolist() == ["A1", "B1"]
    assert audit["original_rows"] == 2
    assert audit["cross_year_overlap_removed"] == 0
    assert audit["rows_after_overlap_removal"] == 2


def test_filter_valid_purchases():
    """Filtering retains only valid paid lines without modifying input."""
    df = pd.DataFrame({
        "Invoice": ["50001", "C50002", "50003", "50004"],
        "Customer ID": [12345, 12345, 12346, 12347],
        "Quantity": [2, -1, 1, 3],
        "Price": [10.0, 10.0, 0.0, 15.0],
    })

    original = df.copy(deep=True)

    cleaned = filter_valid_purchases(df)

    assert cleaned["Invoice"].tolist() == ["50001", "50004"]
    assert len(cleaned) == 2

    pd.testing.assert_frame_equal(df, original)


def test_complete_cleaning_pipeline():
    """Overlap removal and purchase filtering work together."""

    first = pd.DataFrame({
        "Invoice": ["A1", "A2"],
        "InvoiceDate": pd.to_datetime([
            "2010-12-01",
            "2010-12-05",
        ]),
        "Customer ID": [12345, 12346],
        "Quantity": [2, 1],
        "Price": [10.0, 15.0],
    })

    second = pd.DataFrame({
        "Invoice": ["A1", "B1", "B2", "B3"],
        "InvoiceDate": pd.to_datetime([
            "2010-12-01",
            "2011-01-10",
            "2011-01-11",
            "2011-01-12",
        ]),
        "Customer ID": [12345, 12347, None, 12348],
        "Quantity": [2, 3, 1, 1],
        "Price": [10.0, 20.0, 5.0, 0.0],
    })

    combined, overlap_audit = remove_cross_year_overlap(
        first, second
    )

    purchase_audit = calculate_cleaning_audit(combined)
    cleaned = filter_valid_purchases(combined)

    assert overlap_audit["original_rows"] == 6
    assert overlap_audit["cross_year_overlap_removed"] == 1
    assert len(combined) == 5

    assert purchase_audit["valid_purchase_rows"] == 3
    assert purchase_audit["invalid_rows"] == 2

    assert len(cleaned) == 3
    assert cleaned["Invoice"].tolist() == ["A1", "A2", "B1"]


def test_bank_charge_only_invoice_is_excluded():
    """An invoice containing only bank charges is not a purchase."""
    df = pd.DataFrame({
        "Invoice": ["80001", "80001"],
        "StockCode": ["BANK CHARGES", "BANK CHARGES"],
        "Customer ID": [12345, 12345],
        "Quantity": [1, 1],
        "Price": [12.0, 8.0],
    })

    assert identify_valid_purchases(df).tolist() == [False, False]
    assert filter_valid_purchases(df).empty

    audit = calculate_cleaning_audit(df)
    assert audit["bank_charge_rows"] == 2
    assert audit["excluded_bank_charge_rows"] == 2
    assert audit["valid_purchase_rows"] == 0
    assert audit["invalid_rows"] == 2


def test_mixed_invoice_excludes_only_bank_charge_line():
    """Keep genuine paid items from an invoice containing bank charges."""
    df = pd.DataFrame({
        "Invoice": ["80002", "80002", "80002"],
        "StockCode": ["SKU001", "BANK CHARGES", "SKU002"],
        "Customer ID": [12345, 12345, 12345],
        "Quantity": [2, 1, 1],
        "Price": [15.0, 3.0, 7.0],
    })

    assert identify_valid_purchases(df).tolist() == [True, False, True]
    assert filter_valid_purchases(df)["StockCode"].tolist() == [
        "SKU001", "SKU002"
    ]

    audit = calculate_cleaning_audit(df)
    assert audit["excluded_bank_charge_rows"] == 1
    assert audit["valid_purchase_rows"] == 2
    assert audit["invalid_rows"] == 1


def test_bank_charge_code_is_normalized():
    """Case and surrounding whitespace do not bypass the exclusion."""
    df = pd.DataFrame({
        "Invoice": ["80003", "80004", "80005"],
        "StockCode": [" bank charges ", "BaNk ChArGeS", "SKU001"],
        "Customer ID": [12345, 12345, 12345],
        "Quantity": [1, 1, 1],
        "Price": [5.0, 5.0, 5.0],
    })

    assert identify_valid_purchases(df).tolist() == [False, False, True]
    audit = calculate_cleaning_audit(df)
    assert audit["bank_charge_rows"] == 2
    assert audit["excluded_bank_charge_rows"] == 2


def test_bank_charge_audit_avoids_double_counting():
    """Only otherwise valid bank charges count as newly excluded."""
    df = pd.DataFrame({
        "Invoice": ["80006", "C80007", "80008", "80009"],
        "StockCode": ["BANK CHARGES"] * 4,
        "Customer ID": [12345, 12345, None, 12345],
        "Quantity": [1, 1, 1, 1],
        "Price": [4.0, 4.0, 4.0, 0.0],
    })

    audit = calculate_cleaning_audit(df)
    assert audit["bank_charge_rows"] == 4
    assert audit["excluded_bank_charge_rows"] == 1
    assert audit["invalid_rows"] == 4
    assert audit["valid_purchase_rows"] == 0


def test_manual_m_entry_remains_eligible():
    """M-coded manual entries remain in the baseline purchase policy."""
    df = pd.DataFrame({
        "Invoice": ["80010", "80011"],
        "StockCode": ["M", "BANK CHARGES"],
        "Customer ID": [12345, 12345],
        "Quantity": [1, 1],
        "Price": [20.0, 2.0],
    })

    assert identify_valid_purchases(df).tolist() == [True, False]
    assert filter_valid_purchases(df)["StockCode"].tolist() == ["M"]
