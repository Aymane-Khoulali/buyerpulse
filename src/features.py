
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

CUSTOMER_KEY = "Customer ID"
SNAPSHOT_KEY = "ObservationDate"

RFM_COLUMNS = [
    CUSTOMER_KEY,
    SNAPSHOT_KEY,
    "recency_days",
    "frequency",
    "monetary",
    "average_order_value",
    "avg_days_between_orders",
    "purchase_frequency_30d",
]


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


def build_historical_rfm(
    purchase_events: pd.DataFrame,
    snapshots: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build historical RFM and purchase-behavior features.

    Historical cutoff:
        InvoiceDate < ObservationDate

    Features:
        recency_days:
            Elapsed days since the last historical purchase.

        frequency:
            Total number of historical purchase events.

        monetary:
            Total historical qualifying gross order value.

        average_order_value:
            Historical monetary divided by frequency.

        avg_days_between_orders:
            Average elapsed days between consecutive historical
            purchase events. Zero for a customer with only one
            historical purchase (no observed intervals).

        purchase_frequency_30d:
            Number of purchase events in the window:
            [ObservationDate - 30 days, ObservationDate)

    Every input snapshot must have at least one historical purchase.

    The input DataFrames are not modified.
    """
    required_events = {
        CUSTOMER_KEY,
        "Invoice",
        "InvoiceDate",
        "OrderValue",
    }

    required_snapshots = {
        CUSTOMER_KEY,
        SNAPSHOT_KEY,
    }

    missing_events = required_events - set(
        purchase_events.columns
    )
    missing_snapshots = required_snapshots - set(
        snapshots.columns
    )

    if missing_events:
        raise ValueError(
            f"Missing purchase-event columns: {sorted(missing_events)}"
        )

    if missing_snapshots:
        raise ValueError(
            f"Missing snapshot columns: {sorted(missing_snapshots)}"
        )

    events = purchase_events.copy()
    cohort = snapshots[
        [CUSTOMER_KEY, SNAPSHOT_KEY]
    ].copy()

    if cohort.empty:
        return pd.DataFrame(columns=RFM_COLUMNS)

    if cohort[CUSTOMER_KEY].isna().any():
        raise ValueError("Snapshots contain missing Customer IDs.")

    if events[CUSTOMER_KEY].isna().any():
        raise ValueError("Events contain missing Customer IDs.")

    events["InvoiceDate"] = pd.to_datetime(
        events["InvoiceDate"],
        errors="raise",
    )

    cohort[SNAPSHOT_KEY] = pd.to_datetime(
        cohort[SNAPSHOT_KEY],
        errors="raise",
    )

    if events["InvoiceDate"].isna().any():
        raise ValueError("Events contain missing timestamps.")

    if cohort[SNAPSHOT_KEY].isna().any():
        raise ValueError("Snapshots contain missing observation dates.")

    if cohort.duplicated(
        [CUSTOMER_KEY, SNAPSHOT_KEY]
    ).any():
        raise ValueError("Duplicate customer-snapshot keys.")

    if events.duplicated(
        [CUSTOMER_KEY, "Invoice"]
    ).any():
        raise ValueError("Duplicate purchase-event keys.")

    if (
        events["OrderValue"].isna().any()
        or not pd.api.types.is_numeric_dtype(
            events["OrderValue"]
        )
    ):
        raise ValueError(
            "OrderValue must be numeric and non-missing."
        )

    if (events["OrderValue"] <= 0).any():
        raise ValueError("OrderValue must be positive.")

    results = []

    for cutoff in cohort[SNAPSHOT_KEY].sort_values().unique():
        cutoff = pd.Timestamp(cutoff)

        snapshot_customers = cohort.loc[
            cohort[SNAPSHOT_KEY] == cutoff
        ].copy()

        # Strictly historical events only.
        historical = events.loc[
            events["InvoiceDate"] < cutoff
        ].copy()

        historical = historical.sort_values(
            [CUSTOMER_KEY, "InvoiceDate", "Invoice"]
        )

        # Historical RFM aggregates.
        aggregates = (
            historical.groupby(CUSTOMER_KEY)
            .agg(
                last_purchase=("InvoiceDate", "max"),
                frequency=("Invoice", "size"),
                monetary=("OrderValue", "sum"),
            )
            .reset_index()
        )

        # Time between consecutive purchases for each customer.
        historical["days_since_previous_order"] = (
            historical.groupby(CUSTOMER_KEY)["InvoiceDate"]
            .diff()
            .dt.total_seconds()
            / 86400.0
        )

        intervals = (
            historical.groupby(CUSTOMER_KEY)[
                "days_since_previous_order"
            ]
            .mean()
            .reset_index(name="avg_days_between_orders")
        )

        # Rolling 30-day purchase count.
        window_start = cutoff - pd.Timedelta(days=30)

        recent = historical.loc[
            historical["InvoiceDate"] >= window_start
        ]

        recent_counts = (
            recent.groupby(CUSTOMER_KEY)
            .size()
            .reset_index(name="purchase_frequency_30d")
        )

        current = snapshot_customers.merge(
            aggregates,
            on=CUSTOMER_KEY,
            how="left",
            validate="one_to_one",
        )

        if current["frequency"].isna().any():
            raise ValueError(
                "A snapshot customer has no historical purchase "
                f"before {cutoff}."
            )

        current = current.merge(
            intervals,
            on=CUSTOMER_KEY,
            how="left",
            validate="one_to_one",
        )

        current = current.merge(
            recent_counts,
            on=CUSTOMER_KEY,
            how="left",
            validate="one_to_one",
        )

        current["recency_days"] = (
            cutoff - current["last_purchase"]
        ).dt.total_seconds() / 86400.0

        current["frequency"] = (
            current["frequency"].astype("int64")
        )

        current["monetary"] = (
            current["monetary"].astype("float64")
        )

        current["average_order_value"] = (
            current["monetary"] / current["frequency"]
        )

        # One previous purchase produces no interval.
        current["avg_days_between_orders"] = (
            current["avg_days_between_orders"]
            .fillna(0.0)
            .astype("float64")
        )

        # No recent purchases means a genuine count of zero.
        current["purchase_frequency_30d"] = (
            current["purchase_frequency_30d"]
            .fillna(0)
            .astype("int64")
        )

        if (current["recency_days"] <= 0).any():
            raise ValueError(
                "Historical recency must be strictly positive."
            )

        if (current["avg_days_between_orders"] < 0).any():
            raise ValueError(
                "Average days between orders cannot be negative."
            )

        if (
            current["purchase_frequency_30d"]
            > current["frequency"]
        ).any():
            raise AssertionError(
                "30-day frequency exceeds historical frequency."
            )

        results.append(current[RFM_COLUMNS])

    features = pd.concat(results, ignore_index=True)

    features = features.sort_values(
        [SNAPSHOT_KEY, CUSTOMER_KEY]
    ).reset_index(drop=True)

    if len(features) != len(cohort):
        raise AssertionError("Feature row count mismatch.")

    if features.duplicated(
        [CUSTOMER_KEY, SNAPSHOT_KEY]
    ).any():
        raise AssertionError("Duplicate RFM snapshot keys.")

    return features
