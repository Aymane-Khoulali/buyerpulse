"""Leakage-aware historical feature utilities for BuyerPulse."""

import pandas as pd


REQUIRED_PURCHASE_COLUMNS = {
    "Customer ID",
    "Invoice",
    "InvoiceDate",
    "Quantity",
    "Price",
}

MAX_INVOICE_TIMESTAMP_SPAN = pd.Timedelta(minutes=2)


def build_purchase_events(
    purchases: pd.DataFrame,
) -> pd.DataFrame:
    """
    Aggregate qualifying paid transaction lines into purchase events.

    One event is defined by (Customer ID, Invoice).

    Timestamp policy:
    - Identical timestamps are accepted.
    - Different timestamps on the same calendar date are accepted
      when the difference is at most two minutes.
    - The earliest timestamp represents the purchase event.
    - Larger or cross-date discrepancies raise ValueError.

    Repeated transaction lines contribute to LineCount and OrderValue.

    Input must already satisfy the validated BuyerPulse cleaning policy.
    No temporal labels or snapshot features are created here.
    """
    missing = REQUIRED_PURCHASE_COLUMNS - set(purchases.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    output_columns = [
        "Customer ID",
        "Invoice",
        "InvoiceDate",
        "LineCount",
        "OrderValue",
    ]

    if purchases.empty:
        return pd.DataFrame(columns=output_columns)

    df = purchases.copy()

    if df["Customer ID"].isna().any():
        raise ValueError("Purchase data contains missing Customer IDs.")

    invoice = df["Invoice"].astype("string").str.strip()

    if (invoice.isna() | invoice.eq("").fillna(False)).any():
        raise ValueError("Purchase data contains missing invoice IDs.")

    df["Invoice"] = invoice

    df["InvoiceDate"] = pd.to_datetime(
        df["InvoiceDate"],
        errors="raise",
    )

    if df["InvoiceDate"].isna().any():
        raise ValueError("Purchase data contains missing invoice dates.")

    if (
        (df["Quantity"] <= 0).fillna(True).any()
        or (df["Price"] <= 0).fillna(True).any()
    ):
        raise ValueError(
            "Purchase data must contain positive quantities and prices."
        )

    df["LineValue"] = df["Quantity"] * df["Price"]

    if df["LineValue"].isna().any():
        raise ValueError("Purchase data contains invalid monetary values.")

    group_columns = ["Customer ID", "Invoice"]

    timestamp_summary = (
        df.groupby(group_columns)
        .agg(
            first_timestamp=("InvoiceDate", "min"),
            last_timestamp=("InvoiceDate", "max"),
        )
    )

    spans = (
        timestamp_summary["last_timestamp"]
        - timestamp_summary["first_timestamp"]
    )

    same_day = (
        timestamp_summary["first_timestamp"].dt.normalize()
        == timestamp_summary["last_timestamp"].dt.normalize()
    )

    invalid_timestamp_groups = (
        ~same_day
        | (spans > MAX_INVOICE_TIMESTAMP_SPAN)
    )

    if invalid_timestamp_groups.any():
        raise ValueError(
            "Purchase data contains invoice timestamp discrepancies "
            "exceeding the verified two-minute, same-day policy."
        )

    events = (
        df.groupby(group_columns, as_index=False)
        .agg(
            InvoiceDate=("InvoiceDate", "min"),
            LineCount=("Invoice", "size"),
            OrderValue=("LineValue", "sum"),
        )
    )

    events = events.sort_values(
        ["Customer ID", "InvoiceDate", "Invoice"]
    ).reset_index(drop=True)

    return events
