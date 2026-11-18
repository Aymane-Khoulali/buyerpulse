
"""Validated customer-snapshot training-table assembly for BuyerPulse."""

import numpy as np
import pandas as pd

from src.target_labeling import assign_temporal_partition


CUSTOMER_KEY = "Customer ID"
SNAPSHOT_KEY = "ObservationDate"
TARGET_KEY = "repeat_purchase_60d"
PARTITION_KEY = "partition"

KEY_COLUMNS = [CUSTOMER_KEY, SNAPSHOT_KEY]

FEATURE_COLUMNS = [
    "recency_days",
    "frequency",
    "monetary",
    "average_order_value",
    "avg_days_between_orders",
    "purchase_frequency_30d",
    "unique_products",
]

RFM_FEATURE_COLUMNS = FEATURE_COLUMNS[:-1]

TRAINING_COLUMNS = (
    KEY_COLUMNS
    + FEATURE_COLUMNS
    + [TARGET_KEY, PARTITION_KEY]
)

VALID_PARTITIONS = {
    "train",
    "validation",
    "test",
    "embargo",
}

COUNT_FEATURES = [
    "frequency",
    "purchase_frequency_30d",
    "unique_products",
]


def _validate_snapshot_keys(
    frame: pd.DataFrame,
    name: str,
) -> pd.DataFrame:
    """Validate and normalize the snapshot keys of one input."""
    result = frame.copy(deep=True)

    if result[CUSTOMER_KEY].isna().any():
        raise ValueError(
            f"{name} contains missing Customer IDs."
        )

    result[SNAPSHOT_KEY] = pd.to_datetime(
        result[SNAPSHOT_KEY],
        errors="raise",
    )

    if result[SNAPSHOT_KEY].isna().any():
        raise ValueError(
            f"{name} contains missing observation dates."
        )

    if result.duplicated(KEY_COLUMNS).any():
        raise ValueError(
            f"{name} contains duplicate customer-snapshot keys."
        )

    if not (
        result[SNAPSHOT_KEY]
        == result[SNAPSHOT_KEY].dt.normalize()
    ).all():
        raise ValueError(
            f"{name} observation dates must be midnight cutoffs."
        )

    return result


def _validate_feature_values(
    training: pd.DataFrame,
) -> None:
    """Reject invalid numerical feature values."""
    for column in FEATURE_COLUMNS:
        if not pd.api.types.is_numeric_dtype(training[column]):
            raise ValueError(
                f"Feature {column} must be numeric."
            )

    values = training[FEATURE_COLUMNS].to_numpy(
        dtype="float64"
    )

    if not np.isfinite(values).all():
        raise ValueError(
            "Training features contain missing or non-finite values."
        )

    if (values < 0).any():
        raise ValueError(
            "Training features must be nonnegative."
        )

    for column in COUNT_FEATURES:
        counts = training[column].to_numpy(
            dtype="float64"
        )

        if not np.equal(counts, np.floor(counts)).all():
            raise ValueError(
                f"{column} must contain integer counts."
            )

    strictly_positive = [
        "recency_days",
        "frequency",
        "monetary",
        "average_order_value",
        "unique_products",
    ]

    for column in strictly_positive:
        if (training[column] <= 0).any():
            raise ValueError(
                f"{column} must be strictly positive."
            )

    if (
        training["purchase_frequency_30d"]
        > training["frequency"]
    ).any():
        raise ValueError(
            "30-day purchase frequency exceeds historical frequency."
        )

    if (
        (training["frequency"] == 1)
        & (training["avg_days_between_orders"] != 0)
    ).any():
        raise ValueError(
            "Single-purchase snapshots must have zero "
            "average days between orders."
        )


def assemble_training_dataset(
    labels: pd.DataFrame,
    rfm_features: pd.DataFrame,
    product_features: pd.DataFrame,
) -> pd.DataFrame:
    """
    Join historical features to existing customer-snapshot labels.

    Inputs
    ------
    labels:
        Output from generate_target_labels().

    rfm_features:
        Output from build_historical_rfm().

    product_features:
        Output from build_historical_product_diversity().

    Returns
    -------
    One row per eligible customer snapshot, containing:
        - Customer ID
        - ObservationDate
        - Seven historical numerical features
        - repeat_purchase_60d
        - partition

    Rules
    -----
    - Exact one-to-one correspondence between all three inputs.
    - All feature values must be valid and finite.
    - Binary labels and documented partitions are preserved.
    - Embargo snapshots remain present for auditing.
    - No source DataFrame is modified.
    """
    inputs = [
        (
            "labels",
            labels,
            set(KEY_COLUMNS + [TARGET_KEY, PARTITION_KEY]),
        ),
        (
            "rfm_features",
            rfm_features,
            set(KEY_COLUMNS + RFM_FEATURE_COLUMNS),
        ),
        (
            "product_features",
            product_features,
            set(KEY_COLUMNS + ["unique_products"]),
        ),
    ]

    validated = {}

    for name, frame, required in inputs:
        missing = required - set(frame.columns)

        if missing:
            raise ValueError(
                f"{name} missing required columns: {sorted(missing)}"
            )

        validated[name] = _validate_snapshot_keys(
            frame,
            name,
        )

    label_data = validated["labels"][
        KEY_COLUMNS + [TARGET_KEY, PARTITION_KEY]
    ].copy()

    rfm_data = validated["rfm_features"][
        KEY_COLUMNS + RFM_FEATURE_COLUMNS
    ].copy()

    product_data = validated["product_features"][
        KEY_COLUMNS + ["unique_products"]
    ].copy()

    if label_data.empty:
        if not rfm_data.empty or not product_data.empty:
            raise ValueError(
                "Feature rows exist without labeled snapshots."
            )

        return pd.DataFrame(columns=TRAINING_COLUMNS)

    if label_data[TARGET_KEY].isna().any():
        raise ValueError("Target labels contain missing values.")

    if not label_data[TARGET_KEY].isin([0, 1]).all():
        raise ValueError(
            "Target labels must be binary: 0 or 1."
        )

    if not pd.api.types.is_numeric_dtype(
        label_data[TARGET_KEY]
    ):
        raise ValueError(
            "Target labels must be numeric."
        )

    if not label_data[PARTITION_KEY].isin(
        VALID_PARTITIONS
    ).all():
        raise ValueError(
            "Labels contain invalid partition values."
        )

    # Validate all distinct cutoffs against the agreed schedule.
    for cutoff, group in label_data.groupby(SNAPSHOT_KEY):
        expected = assign_temporal_partition(cutoff)

        if not group[PARTITION_KEY].eq(expected).all():
            raise ValueError(
                "Partition mismatch at observation cutoff "
                f"{cutoff}."
            )

    training = label_data.merge(
        rfm_data,
        on=KEY_COLUMNS,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    if not training["_merge"].eq("both").all():
        raise ValueError(
            "RFM features and labels have unmatched snapshot keys."
        )

    training = training.drop(columns="_merge")

    training = training.merge(
        product_data,
        on=KEY_COLUMNS,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    if not training["_merge"].eq("both").all():
        raise ValueError(
            "Product features and labels have unmatched snapshot keys."
        )

    training = training.drop(columns="_merge")

    _validate_feature_values(training)

    training = training[TRAINING_COLUMNS]

    training = training.sort_values(
        [SNAPSHOT_KEY, CUSTOMER_KEY]
    ).reset_index(drop=True)

    if len(training) != len(label_data):
        raise AssertionError(
            "Training dataset row count mismatch."
        )

    if training.duplicated(KEY_COLUMNS).any():
        raise AssertionError(
            "Duplicate training snapshot keys."
        )

    return training
