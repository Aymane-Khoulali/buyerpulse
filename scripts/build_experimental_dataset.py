"""Build the separate BuyerPulse 10-feature exploratory dataset.

Usage:
    python scripts/build_experimental_dataset.py

The original seven-feature training CSV is never overwritten.
Only train and validation snapshots are exported.
No experimental model is fitted or evaluated here.
"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from src.cleaning import (
    filter_valid_purchases,
    remove_cross_year_overlap,
)
from src.experimental_features import (
    EXPERIMENTAL_FEATURE_COLUMNS,
    build_experimental_features,
)
from src.features import build_purchase_events
from src.training_dataset import (
    FEATURE_COLUMNS,
    KEY_COLUMNS,
    PARTITION_KEY,
    TARGET_KEY,
)


ROOT = Path(__file__).resolve().parents[1]

RAW_WORKBOOK = ROOT / "data/raw/online_retail_II.xlsx"

ORIGINAL_DATASET = (
    ROOT / "data/processed/buyerpulse_training.csv"
)

EXPERIMENTAL_DATASET = (
    ROOT
    / "data/processed/buyerpulse_experimental_10_features.csv"
)

EXPECTED_ORIGINAL_SHA256 = (
    "c68b73c3c53e8d7e986a5dce9863747"
    "e71372acd7d65c6c86ef6d6b96bb9b16a"
)

EXPECTED_PARTITIONS = {
    "train": 32873,
    "validation": 9538,
}

EXPECTED_TOTAL = sum(EXPECTED_PARTITIONS.values())

EXPERIMENTAL_COLUMNS = (
    KEY_COLUMNS
    + FEATURE_COLUMNS
    + EXPERIMENTAL_FEATURE_COLUMNS
    + [TARGET_KEY, PARTITION_KEY]
)


def sha256(path):
    """Calculate a file fingerprint without changing the file."""
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def load_original_dataset():
    """Read and verify the frozen dataset's integrity."""
    if not ORIGINAL_DATASET.is_file():
        raise FileNotFoundError(ORIGINAL_DATASET)

    before = sha256(ORIGINAL_DATASET)

    if before != EXPECTED_ORIGINAL_SHA256:
        raise ValueError(
            "Original dataset fingerprint differs from "
            "the previously verified SHA-256."
        )

    frame = pd.read_csv(
        ORIGINAL_DATASET,
        parse_dates=["ObservationDate"],
    )

    if len(frame) != 77165:
        raise ValueError("Unexpected original row count")

    if frame.duplicated(KEY_COLUMNS).any():
        raise ValueError("Duplicate original snapshot keys")

    required = set(
        KEY_COLUMNS
        + FEATURE_COLUMNS
        + [TARGET_KEY, PARTITION_KEY]
    )

    if not required.issubset(frame.columns):
        raise ValueError("Original dataset schema mismatch")

    counts = frame[PARTITION_KEY].value_counts()

    if (
        counts.get("train", 0) != 32873
        or counts.get("validation", 0) != 9538
        or counts.get("test", 0) != 15830
        or counts.get("embargo", 0) != 18924
    ):
        raise ValueError("Original partition counts mismatch")

    development = frame.loc[
        frame[PARTITION_KEY].isin(
            ["train", "validation"]
        ),
        EXPERIMENTAL_COLUMNS[:len(KEY_COLUMNS + FEATURE_COLUMNS)]
        + [TARGET_KEY, PARTITION_KEY],
    ].copy()

    if len(development) != EXPECTED_TOTAL:
        raise ValueError("Unexpected development row count")

    return development


def load_purchase_events():
    """Reuse the established cleaning and event-building policy."""
    if not RAW_WORKBOOK.is_file():
        raise FileNotFoundError(RAW_WORKBOOK)

    print("Loading original Online Retail II workbook...")

    first = pd.read_excel(
        RAW_WORKBOOK,
        sheet_name="Year 2009-2010",
    )

    second = pd.read_excel(
        RAW_WORKBOOK,
        sheet_name="Year 2010-2011",
    )

    print("Applying established cross-year cleaning...")

    combined, _ = remove_cross_year_overlap(
        first,
        second,
    )

    cleaned = filter_valid_purchases(combined)

    print("Building validated historical purchase events...")

    return build_purchase_events(cleaned)


def assemble_experimental_dataset(
    development,
    additional,
):
    """Merge on exact customer-snapshot keys and validate results."""
    if development.duplicated(KEY_COLUMNS).any():
        raise ValueError("Duplicate development keys")

    if additional.duplicated(KEY_COLUMNS).any():
        raise ValueError("Duplicate experimental keys")

    joined = development.merge(
        additional,
        on=KEY_COLUMNS,
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if not joined["_merge"].eq("both").all():
        raise ValueError(
            "Some original snapshots have no experimental features"
        )

    joined = joined.drop(columns=["_merge"])

    joined = joined[EXPERIMENTAL_COLUMNS]

    if len(joined) != EXPECTED_TOTAL:
        raise ValueError("Experimental row count mismatch")

    if joined.duplicated(KEY_COLUMNS).any():
        raise ValueError("Duplicate merged snapshot keys")

    if not joined[PARTITION_KEY].isin(
        ["train", "validation"]
    ).all():
        raise ValueError(
            "Experimental dataset contains a forbidden partition"
        )

    actual_counts = joined[PARTITION_KEY].value_counts()

    for partition, expected in EXPECTED_PARTITIONS.items():
        if actual_counts.get(partition, 0) != expected:
            raise ValueError(
                f"Unexpected {partition} partition size"
            )

    numeric_columns = (
        FEATURE_COLUMNS + EXPERIMENTAL_FEATURE_COLUMNS
    )

    values = joined[numeric_columns].to_numpy(
        dtype=float
    )

    if not np.isfinite(values).all():
        raise ValueError("Non-finite experimental feature values")

    if (values < 0).any():
        raise ValueError(
            "Experimental features must be nonnegative"
        )

    if joined[TARGET_KEY].isna().any():
        raise ValueError("Missing original target labels")

    original_columns = (
        KEY_COLUMNS
        + FEATURE_COLUMNS
        + [TARGET_KEY, PARTITION_KEY]
    )

    # Confirm that merging did not alter any original values.
    original_order = development[
        original_columns
    ].reset_index(drop=True)

    merged_order = joined[
        original_columns
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        original_order,
        merged_order,
        check_dtype=True,
        check_exact=True,
    )

    return joined


def main():
    print("=== BUYERPULSE EXPERIMENTAL DATASET BUILDER ===")

    if EXPERIMENTAL_DATASET.exists():
        raise FileExistsError(
            "Experimental output already exists. "
            "Refusing to overwrite it."
        )

    original_hash_before = sha256(ORIGINAL_DATASET)

    print("\nVerifying original frozen dataset...")
    development = load_original_dataset()

    print("Development snapshots:", len(development))

    events = load_purchase_events()

    print("Purchase events:", len(events))

    print("\nComputing three strictly historical features...")

    additional = build_experimental_features(
        purchase_events=events,
        snapshots=development[KEY_COLUMNS],
    )

    print("New feature rows:", len(additional))

    print("\nMerging original and additional features...")

    experimental = assemble_experimental_dataset(
        development,
        additional,
    )

    if sha256(ORIGINAL_DATASET) != original_hash_before:
        raise AssertionError(
            "Original dataset changed unexpectedly"
        )

    if original_hash_before != EXPECTED_ORIGINAL_SHA256:
        raise AssertionError(
            "Original frozen dataset checksum mismatch"
        )

    EXPERIMENTAL_DATASET.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Exclusive creation: never overwrite an existing output.
    with EXPERIMENTAL_DATASET.open(
        "x",
        encoding="utf-8",
        newline="",
    ) as handle:
        experimental.to_csv(
            handle,
            index=False,
            lineterminator="\n",
        )

    after = sha256(ORIGINAL_DATASET)

    if after != original_hash_before:
        raise AssertionError(
            "Original dataset changed after export"
        )

    print("\n=== EXPERIMENTAL DATASET SUMMARY ===")
    print("Output:", EXPERIMENTAL_DATASET)
    print("Rows:", len(experimental))
    print("Columns:", len(experimental.columns))
    print(
        "Numerical features:",
        len(FEATURE_COLUMNS + EXPERIMENTAL_FEATURE_COLUMNS),
    )

    print("\nPartitions:")
    print(
        experimental[PARTITION_KEY]
        .value_counts()
        .to_string()
    )

    print("\nNew feature distributions:")
    print(
        experimental[EXPERIMENTAL_FEATURE_COLUMNS]
        .describe()
        .round(3)
        .to_string()
    )

    print("\nOriginal SHA-256:", after)
    print(
        "Experimental SHA-256:",
        sha256(EXPERIMENTAL_DATASET),
    )

    print("\nPASS: Original seven-feature dataset unchanged.")
    print("PASS: Only training and validation rows exported.")
    print("PASS: Original targets and partitions preserved.")
    print("PASS: No held-out test model evaluation.")


if __name__ == "__main__":
    main()
