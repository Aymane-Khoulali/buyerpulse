"""Data-cleaning utilities for BuyerPulse."""

import pandas as pd

def identify_valid_purchases(df: pd.DataFrame) -> pd.Series:
    """
    Identify qualifying paid purchase lines.
    A transaction qualifies when:
    - Customer ID is present.
    - Invoice does not start with C.
    - Quantity is positive.
    - Price is positive.
    Returns a Boolean Series aligned with the input DataFrame.
    """
    invoice = df["Invoice"].astype("string").str.strip()
    valid = (
        invoice.notna()
        & invoice.ne("")
        & df["Customer ID"].notna()
        & ~invoice.str.startswith("C", na=False)
        & (df["Quantity"] > 0)
        & (df["Price"] > 0)
    )
    return valid

def calculate_cleaning_audit(df: pd.DataFrame) -> dict:
    """
    Calculate data-quality and valid-purchase audit counts.
    Individual anomaly categories can overlap.
    No transaction rows are modified or deleted.
    """
    invoice = df["Invoice"].astype("string").str.strip()
    missing_invoice = invoice.isna() | invoice.eq("").fillna(False)
    cancelled = invoice.str.startswith("C", na=False)
    missing_customer = df["Customer ID"].isna()
    non_positive_quantity = df["Quantity"] <= 0
    non_positive_price = df["Price"] <= 0
    valid = identify_valid_purchases(df)
    audit = {
        "total_rows": len(df),
        "missing_invoice_rows": int(missing_invoice.sum()),
        "missing_customer_id_rows": int(missing_customer.sum()),
        "cancelled_invoice_rows": int(cancelled.sum()),
        "non_positive_quantity_rows": int(non_positive_quantity.sum()),
        "non_positive_price_rows": int(non_positive_price.sum()),
        "invalid_rows": int((~valid).sum()),
        "valid_purchase_rows": int(valid.sum()),
    }
    if "Description" in df.columns:
        audit["missing_description_rows"] = int(
            df["Description"].isna().sum()
        )
    assert (
        audit["valid_purchase_rows"] + audit["invalid_rows"]
        == audit["total_rows"]
    )
    return audit

def remove_cross_year_overlap(
    first_year: pd.DataFrame,
    second_year: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """
    Remove the verified December 1-9, 2010 overlap
    from the second worksheet only.
    Preserve all rows from the first worksheet and
    all non-overlapping rows from the second worksheet.
    Returns:
        combined: DataFrame after overlap removal.
        audit: Dictionary containing removal statistics.
    """
    start = pd.Timestamp("2010-12-01")
    end = pd.Timestamp("2010-12-10")
    overlap_mask = (
        second_year["InvoiceDate"].ge(start)
        & second_year["InvoiceDate"].lt(end)
    )
    removed_count = int(overlap_mask.sum())
    second_clean = second_year.loc[~overlap_mask].copy()
    combined = pd.concat(
        [first_year, second_clean],
        ignore_index=True,
    )
    audit = {
        "original_rows": len(first_year) + len(second_year),
        "cross_year_overlap_removed": removed_count,
        "rows_after_overlap_removal": len(combined),
    }
    assert (
        audit["original_rows"]
        - audit["cross_year_overlap_removed"]
        == audit["rows_after_overlap_removal"]
    )
    return combined, audit


def filter_valid_purchases(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return only qualifying paid purchase lines.

    The original input DataFrame is not modified.
    The original column structure is preserved.
    """
    valid_mask = identify_valid_purchases(df)

    cleaned = df.loc[valid_mask].copy()

    return cleaned
