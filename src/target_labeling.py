"""Leakage-safe 60-day repurchase target generation for BuyerPulse."""

from collections.abc import Iterable

import pandas as pd


CUSTOMER_KEY = "Customer ID"
SNAPSHOT_KEY = "ObservationDate"
TIMESTAMP_KEY = "InvoiceDate"
TARGET_KEY = "repeat_purchase_60d"


def monthly_observation_schedule(
    start: str = "2010-04-01",
    end: str = "2011-10-01",
) -> pd.DatetimeIndex:
    """Create monthly observation cutoffs at midnight."""
    dates = pd.date_range(start=start, end=end, freq="MS")

    if dates.empty:
        raise ValueError("Observation schedule cannot be empty.")

    return dates


def assign_temporal_partition(
    observation_date: str | pd.Timestamp,
) -> str:
    """Assign the documented chronological modeling partition."""
    date = pd.Timestamp(observation_date)

    if pd.Timestamp("2010-04-01") <= date <= pd.Timestamp("2011-01-01"):
        return "train"

    if pd.Timestamp("2011-02-01") <= date <= pd.Timestamp("2011-03-01"):
        return "embargo"

    if pd.Timestamp("2011-04-01") <= date <= pd.Timestamp("2011-05-01"):
        return "validation"

    if pd.Timestamp("2011-06-01") <= date <= pd.Timestamp("2011-07-01"):
        return "embargo"

    if pd.Timestamp("2011-08-01") <= date <= pd.Timestamp("2011-10-01"):
        return "test"

    raise ValueError(
        f"Observation date outside the documented split: {date}"
    )


def generate_target_labels(
    cleaned_transactions: pd.DataFrame,
    observation_dates: Iterable,
    data_end: str | pd.Timestamp,
    horizon_days: int = 60,
) -> pd.DataFrame:
    """
    Generate leakage-safe binary customer repurchase labels.

    Input must contain qualifying purchases from the merged
    BuyerPulse cleaning pipeline.

    Historical eligibility:
        InvoiceDate < ObservationDate

    Future positive-label window:
        ObservationDate <= InvoiceDate
        InvoiceDate < ObservationDate + horizon_days

    A label is generated only when the full future
    observation window is available.

    Returns one row per eligible customer-snapshot pair,
    including the chronological modeling partition.
    """
    if not isinstance(horizon_days, int) or horizon_days <= 0:
        raise ValueError("horizon_days must be a positive integer.")

    required_columns = {CUSTOMER_KEY, TIMESTAMP_KEY}
    missing_columns = required_columns - set(cleaned_transactions.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    transactions = cleaned_transactions[
        [CUSTOMER_KEY, TIMESTAMP_KEY]
    ].copy()

    if transactions[CUSTOMER_KEY].isna().any():
        raise ValueError(
            "Input contains missing Customer IDs. "
            "Apply the merged cleaning pipeline first."
        )

    transactions[TIMESTAMP_KEY] = pd.to_datetime(
        transactions[TIMESTAMP_KEY],
        errors="raise",
    )

    if transactions[TIMESTAMP_KEY].isna().any():
        raise ValueError("Input contains missing InvoiceDate values.")

    cutoff_dates = pd.DatetimeIndex(
        pd.to_datetime(list(observation_dates))
    )

    if cutoff_dates.empty:
        raise ValueError("Observation schedule cannot be empty.")

    if cutoff_dates.hasnans:
        raise ValueError("Observation dates cannot contain missing values.")

    if cutoff_dates.has_duplicates:
        raise ValueError("Duplicate observation dates are not allowed.")

    cutoff_dates = cutoff_dates.sort_values()
    coverage_end = pd.Timestamp(data_end)
    horizon = pd.Timedelta(days=horizon_days)

    if pd.isna(coverage_end):
        raise ValueError("data_end must be a valid timestamp.")

    results = []

    for cutoff in cutoff_dates:
        window_end = cutoff + horizon

        # A full 60-day future window must be observable.
        if window_end > coverage_end:
            continue

        historical = transactions.loc[
            transactions[TIMESTAMP_KEY] < cutoff,
            CUSTOMER_KEY,
        ]

        eligible_customers = historical.drop_duplicates()

        if eligible_customers.empty:
            continue

        future = transactions.loc[
            (transactions[TIMESTAMP_KEY] >= cutoff)
            & (transactions[TIMESTAMP_KEY] < window_end),
            CUSTOMER_KEY,
        ]

        returning_customers = set(future.unique())

        snapshot = pd.DataFrame({
            CUSTOMER_KEY: eligible_customers.to_numpy(),
            SNAPSHOT_KEY: cutoff,
        })

        snapshot[TARGET_KEY] = (
            snapshot[CUSTOMER_KEY]
            .isin(returning_customers)
            .astype("int8")
        )

        snapshot["partition"] = assign_temporal_partition(cutoff)

        results.append(snapshot)

    output_columns = [
        CUSTOMER_KEY,
        SNAPSHOT_KEY,
        TARGET_KEY,
        "partition",
    ]

    if not results:
        return pd.DataFrame(columns=output_columns).astype({
            TARGET_KEY: "int8",
        })

    labels = pd.concat(results, ignore_index=True)

    if labels.duplicated(
        subset=[CUSTOMER_KEY, SNAPSHOT_KEY]
    ).any():
        raise ValueError("Duplicate customer-snapshot keys detected.")

    labels = labels.sort_values(
        [SNAPSHOT_KEY, CUSTOMER_KEY]
    ).reset_index(drop=True)

    return labels[output_columns]
