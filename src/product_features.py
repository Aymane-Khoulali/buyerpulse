
"""Leakage-safe historical product-diversity features for BuyerPulse."""

import pandas as pd


CUSTOMER_KEY = "Customer ID"
SNAPSHOT_KEY = "ObservationDate"
TIMESTAMP_KEY = "InvoiceDate"
PRODUCT_KEY = "StockCode"

PRODUCT_FEATURE_COLUMNS = [
    CUSTOMER_KEY,
    SNAPSHOT_KEY,
    "unique_products",
]


def build_historical_product_diversity(
    cleaned_purchases: pd.DataFrame,
    snapshots: pd.DataFrame,
) -> pd.DataFrame:
    """
    Count distinct historical products for every customer snapshot.

    Historical window:
        InvoiceDate < ObservationDate

    Product identifiers are normalized to stripped strings.
    Stock code M remains included under the provisional baseline
    cleaning policy.

    Parameters
    ----------
    cleaned_purchases:
        Qualifying paid transaction lines after BuyerPulse cleaning.

    snapshots:
        Customer-snapshot records from the target-labeling module.
        Only Customer ID and ObservationDate are used.

    Returns
    -------
    DataFrame with:
        Customer ID
        ObservationDate
        unique_products

    Each snapshot must have at least one historical qualifying
    purchase line. Input DataFrames are not modified.
    """
    required_purchases = {
        CUSTOMER_KEY,
        TIMESTAMP_KEY,
        PRODUCT_KEY,
    }

    required_snapshots = {
        CUSTOMER_KEY,
        SNAPSHOT_KEY,
    }

    missing_purchases = (
        required_purchases - set(cleaned_purchases.columns)
    )

    missing_snapshots = (
        required_snapshots - set(snapshots.columns)
    )

    if missing_purchases:
        raise ValueError(
            "Missing cleaned-purchase columns: "
            f"{sorted(missing_purchases)}"
        )

    if missing_snapshots:
        raise ValueError(
            "Missing snapshot columns: "
            f"{sorted(missing_snapshots)}"
        )

    purchases = cleaned_purchases[
        [CUSTOMER_KEY, TIMESTAMP_KEY, PRODUCT_KEY]
    ].copy()

    cohort = snapshots[
        [CUSTOMER_KEY, SNAPSHOT_KEY]
    ].copy()

    if cohort.empty:
        return pd.DataFrame(columns=PRODUCT_FEATURE_COLUMNS)

    if cohort[CUSTOMER_KEY].isna().any():
        raise ValueError(
            "Snapshots contain missing Customer IDs."
        )

    if purchases[CUSTOMER_KEY].isna().any():
        raise ValueError(
            "Purchases contain missing Customer IDs."
        )

    purchases[TIMESTAMP_KEY] = pd.to_datetime(
        purchases[TIMESTAMP_KEY],
        errors="raise",
    )

    cohort[SNAPSHOT_KEY] = pd.to_datetime(
        cohort[SNAPSHOT_KEY],
        errors="raise",
    )

    if purchases[TIMESTAMP_KEY].isna().any():
        raise ValueError(
            "Purchases contain missing invoice dates."
        )

    if cohort[SNAPSHOT_KEY].isna().any():
        raise ValueError(
            "Snapshots contain missing observation dates."
        )

    if cohort.duplicated(
        [CUSTOMER_KEY, SNAPSHOT_KEY]
    ).any():
        raise ValueError(
            "Duplicate customer-snapshot keys."
        )

    purchases[PRODUCT_KEY] = (
        purchases[PRODUCT_KEY]
        .astype("string")
        .str.strip()
    )

    if (
        purchases[PRODUCT_KEY].isna().any()
        or purchases[PRODUCT_KEY].eq("").any()
    ):
        raise ValueError(
            "Purchases contain missing or blank StockCodes."
        )

    results = []

    # Compute independently at every observation cutoff.
    # Events exactly at the cutoff are excluded.
    for cutoff in cohort[SNAPSHOT_KEY].sort_values().unique():
        cutoff = pd.Timestamp(cutoff)

        current_snapshots = cohort.loc[
            cohort[SNAPSHOT_KEY] == cutoff
        ].copy()

        historical = purchases.loc[
            purchases[TIMESTAMP_KEY] < cutoff
        ]

        product_counts = (
            historical.groupby(CUSTOMER_KEY)[PRODUCT_KEY]
            .nunique()
            .reset_index(name="unique_products")
        )

        current = current_snapshots.merge(
            product_counts,
            on=CUSTOMER_KEY,
            how="left",
            validate="one_to_one",
        )

        if current["unique_products"].isna().any():
            raise ValueError(
                "A snapshot customer has no historical "
                f"qualifying purchase lines before {cutoff}."
            )

        current["unique_products"] = (
            current["unique_products"].astype("int64")
        )

        if (current["unique_products"] < 1).any():
            raise AssertionError(
                "Historical product diversity must be positive."
            )

        results.append(
            current[PRODUCT_FEATURE_COLUMNS]
        )

    features = pd.concat(
        results,
        ignore_index=True,
    )

    features = features.sort_values(
        [SNAPSHOT_KEY, CUSTOMER_KEY]
    ).reset_index(drop=True)

    if len(features) != len(cohort):
        raise AssertionError(
            "Product feature row count mismatch."
        )

    if features.duplicated(
        [CUSTOMER_KEY, SNAPSHOT_KEY]
    ).any():
        raise AssertionError(
            "Duplicate product-diversity snapshot keys."
        )

    return features
