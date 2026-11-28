"""Leakage-safe exploratory features for BuyerPulse.

These features are separate from the frozen seven-feature
production and final-evaluation pipeline.

Every feature uses purchase events strictly before its
customer snapshot's ObservationDate.
"""

import numpy as np
import pandas as pd


CUSTOMER_KEY = "Customer ID"
SNAPSHOT_KEY = "ObservationDate"

EXPERIMENTAL_FEATURE_COLUMNS = [
    "std_days_between_orders",
    "monetary_90d",
    "customer_tenure_days",
]

OUTPUT_COLUMNS = [
    CUSTOMER_KEY,
    SNAPSHOT_KEY,
    *EXPERIMENTAL_FEATURE_COLUMNS,
]


def build_experimental_features(
    purchase_events: pd.DataFrame,
    snapshots: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate three exploratory historical features.

    Inputs
    ------
    purchase_events:
        Validated purchase events containing Customer ID,
        Invoice, InvoiceDate, and OrderValue.

    snapshots:
        Customer-snapshot records containing Customer ID
        and ObservationDate.

    Rules
    -----
    - Purchase events must be uniquely identified by
      (Customer ID, Invoice).
    - Each snapshot must have historical purchase activity.
    - Only InvoiceDate < ObservationDate is allowed.
    - 90-day monetary window is [cutoff - 90 days, cutoff).
    - Tenure starts at the earliest observed purchase.
    - Inter-order standard deviation uses ddof=1.
    - Fewer than two observed intervals => std = 0.
    - Inputs are never modified.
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
            f"Missing purchase-event columns: "
            f"{sorted(missing_events)}"
        )

    if missing_snapshots:
        raise ValueError(
            f"Missing snapshot columns: "
            f"{sorted(missing_snapshots)}"
        )

    events = purchase_events[
        [
            CUSTOMER_KEY,
            "Invoice",
            "InvoiceDate",
            "OrderValue",
        ]
    ].copy(deep=True)

    cohort = snapshots[
        [CUSTOMER_KEY, SNAPSHOT_KEY]
    ].copy(deep=True)

    if cohort.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    if events.empty:
        raise ValueError(
            "Purchase events cannot be empty for nonempty snapshots"
        )

    if events[
        [CUSTOMER_KEY, "Invoice", "InvoiceDate"]
    ].isna().any().any():
        raise ValueError(
            "Purchase-event keys and timestamps cannot be missing"
        )

    if cohort[
        [CUSTOMER_KEY, SNAPSHOT_KEY]
    ].isna().any().any():
        raise ValueError(
            "Customer-snapshot keys cannot be missing"
        )

    if events.duplicated(
        [CUSTOMER_KEY, "Invoice"]
    ).any():
        raise ValueError("Duplicate purchase-event keys")

    if cohort.duplicated(
        [CUSTOMER_KEY, SNAPSHOT_KEY]
    ).any():
        raise ValueError("Duplicate customer-snapshot keys")

    events["InvoiceDate"] = pd.to_datetime(
        events["InvoiceDate"],
        errors="raise",
    )

    cohort[SNAPSHOT_KEY] = pd.to_datetime(
        cohort[SNAPSHOT_KEY],
        errors="raise",
    )

    if (
        events["InvoiceDate"].isna().any()
        or cohort[SNAPSHOT_KEY].isna().any()
    ):
        raise ValueError(
            "Purchase and snapshot dates must be valid"
        )

    if not (
        cohort[SNAPSHOT_KEY]
        == cohort[SNAPSHOT_KEY].dt.normalize()
    ).all():
        raise ValueError(
            "Observation dates must be midnight cutoffs"
        )

    if not pd.api.types.is_numeric_dtype(
        events["OrderValue"]
    ):
        raise ValueError("OrderValue must be numeric")

    amounts = events["OrderValue"].to_numpy(dtype=float)

    if (
        not np.isfinite(amounts).all()
        or np.any(amounts <= 0)
    ):
        raise ValueError(
            "OrderValue must be finite and strictly positive"
        )

    events = events.sort_values(
        [CUSTOMER_KEY, "InvoiceDate", "Invoice"]
    ).reset_index(drop=True)

    results = []

    for cutoff in sorted(cohort[SNAPSHOT_KEY].unique()):
        cutoff = pd.Timestamp(cutoff)

        current_snapshots = cohort.loc[
            cohort[SNAPSHOT_KEY].eq(cutoff)
        ].copy()

        historical = events.loc[
            events["InvoiceDate"] < cutoff
        ].copy()

        historical = historical.sort_values(
            [CUSTOMER_KEY, "InvoiceDate", "Invoice"]
        )

        grouped = historical.groupby(CUSTOMER_KEY)

        first_purchases = (
            grouped["InvoiceDate"]
            .min()
            .reset_index(name="first_purchase")
        )

        current = current_snapshots.merge(
            first_purchases,
            on=CUSTOMER_KEY,
            how="left",
            validate="one_to_one",
        )

        if current["first_purchase"].isna().any():
            raise ValueError(
                f"Snapshot customer has no historical purchase "
                f"before {cutoff}"
            )

        current["customer_tenure_days"] = (
            cutoff - current["first_purchase"]
        ).dt.total_seconds() / 86400.0

        recent_start = cutoff - pd.Timedelta(days=90)

        recent = historical.loc[
            historical["InvoiceDate"] >= recent_start
        ]

        recent_spending = (
            recent.groupby(CUSTOMER_KEY)["OrderValue"]
            .sum()
            .reset_index(name="monetary_90d")
        )

        current = current.merge(
            recent_spending,
            on=CUSTOMER_KEY,
            how="left",
            validate="one_to_one",
        )

        current["monetary_90d"] = (
            current["monetary_90d"]
            .fillna(0.0)
            .astype(float)
        )

        historical["days_since_previous_order"] = (
            historical.groupby(CUSTOMER_KEY)["InvoiceDate"]
            .diff()
            .dt.total_seconds()
            / 86400.0
        )

        interval_spread = (
            historical.groupby(CUSTOMER_KEY)[
                "days_since_previous_order"
            ]
            .std(ddof=1)
            .reset_index(name="std_days_between_orders")
        )

        current = current.merge(
            interval_spread,
            on=CUSTOMER_KEY,
            how="left",
            validate="one_to_one",
        )

        current["std_days_between_orders"] = (
            current["std_days_between_orders"]
            .fillna(0.0)
            .astype(float)
        )

        numeric = current[
            EXPERIMENTAL_FEATURE_COLUMNS
        ].to_numpy(dtype=float)

        if not np.isfinite(numeric).all():
            raise ValueError(
                "Experimental features contain non-finite values"
            )

        if np.any(numeric < 0):
            raise ValueError(
                "Experimental features must be nonnegative"
            )

        results.append(current[OUTPUT_COLUMNS])

    output = pd.concat(
        results,
        ignore_index=True,
    )

    output = output.sort_values(
        [SNAPSHOT_KEY, CUSTOMER_KEY]
    ).reset_index(drop=True)

    if len(output) != len(cohort):
        raise AssertionError(
            "Experimental feature row count mismatch"
        )

    if output.duplicated(
        [CUSTOMER_KEY, SNAPSHOT_KEY]
    ).any():
        raise AssertionError(
            "Duplicate experimental customer snapshots"
        )

    return output[OUTPUT_COLUMNS]
