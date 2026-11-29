"""Reproducible descriptive statistics for BuyerPulse features.

Analyzes only chronological train and validation snapshots.
Produces aggregate feature statistics for the dashboard and report.

No model fitting, predictions, or held-out test evaluation.
"""

import csv
from pathlib import Path

import numpy as np
import pandas as pd

from src.training_dataset import FEATURE_COLUMNS


DATASET_PATH = Path(
    "data/processed/buyerpulse_training.csv"
)

OUTPUT_PATH = Path(
    "reports/tables/feature_statistics.csv"
)

DEVELOPMENT_PARTITIONS = ("train", "validation")

EXPECTED_SAMPLES = {
    "train": 32873,
    "validation": 9538,
}

FIELDNAMES = [
    "partition",
    "feature",
    "samples",
    "missing_values",
    "mean",
    "variance",
    "standard_deviation",
    "median",
    "minimum",
    "q1",
    "q3",
    "maximum",
]


def compute_feature_statistics(
    frame: pd.DataFrame,
    partition: str,
) -> list[dict]:
    """Compute aggregate statistics for one partition."""

    if partition not in DEVELOPMENT_PARTITIONS:
        raise ValueError(
            f"Unsupported partition: {partition}"
        )

    missing_columns = set(FEATURE_COLUMNS) - set(
        frame.columns
    )

    if missing_columns:
        raise ValueError(
            f"Missing feature columns: {sorted(missing_columns)}"
        )

    if frame.empty:
        raise ValueError("Cannot analyze an empty partition")

    records = []

    for feature in FEATURE_COLUMNS:
        values = pd.to_numeric(
            frame[feature],
            errors="raise",
        )

        missing_count = int(values.isna().sum())

        if missing_count:
            raise ValueError(
                f"{feature} contains {missing_count} missing values"
            )

        numeric = values.to_numpy(dtype=float)

        if not np.isfinite(numeric).all():
            raise ValueError(
                f"{feature} contains non-finite values"
            )

        if len(numeric) < 2:
            raise ValueError(
                "At least two observations are required "
                "for sample variance"
            )

        records.append({
            "partition": partition,
            "feature": feature,
            "samples": len(numeric),
            "missing_values": missing_count,
            "mean": float(np.mean(numeric)),
            "variance": float(np.var(numeric, ddof=1)),
            "standard_deviation": float(
                np.std(numeric, ddof=1)
            ),
            "median": float(np.median(numeric)),
            "minimum": float(np.min(numeric)),
            "q1": float(np.quantile(numeric, 0.25)),
            "q3": float(np.quantile(numeric, 0.75)),
            "maximum": float(np.max(numeric)),
        })

    return records


def build_feature_statistics(
    dataset: pd.DataFrame,
) -> list[dict]:
    """Analyze exactly the train and validation partitions."""

    required = {"partition", *FEATURE_COLUMNS}

    missing = required - set(dataset.columns)

    if missing:
        raise ValueError(
            f"Missing dataset columns: {sorted(missing)}"
        )

    records = []

    for partition in DEVELOPMENT_PARTITIONS:
        subset = dataset.loc[
            dataset["partition"].eq(partition),
            FEATURE_COLUMNS,
        ].copy()

        expected = EXPECTED_SAMPLES[partition]

        if len(subset) != expected:
            raise ValueError(
                f"{partition} expected {expected} snapshots, "
                f"found {len(subset)}"
            )

        records.extend(
            compute_feature_statistics(
                subset,
                partition,
            )
        )

    if len(records) != 14:
        raise ValueError(
            "Expected seven features for two partitions"
        )

    return records


def main() -> None:
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(DATASET_PATH)

    # Read only the columns needed for descriptive analysis.
    columns = ["partition", *FEATURE_COLUMNS]

    dataset = pd.read_csv(
        DATASET_PATH,
        usecols=columns,
    )

    records = build_feature_statistics(dataset)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=FIELDNAMES,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(records)

    print("=== BUYERPULSE FEATURE STATISTICS ===")
    print(f"Output: {OUTPUT_PATH}")
    print(f"Features: {len(FEATURE_COLUMNS)}")
    print(f"Statistics records: {len(records)}")

    print("\n=== TRAINING FEATURE SUMMARY ===")

    for record in records:
        if record["partition"] != "train":
            continue

        print(
            f"{record['feature']:28s} "
            f"mean={record['mean']:12.4f} "
            f"variance={record['variance']:14.4f} "
            f"median={record['median']:12.4f}"
        )

    print("\n=== VALIDATION FEATURE SUMMARY ===")

    for record in records:
        if record["partition"] != "validation":
            continue

        print(
            f"{record['feature']:28s} "
            f"mean={record['mean']:12.4f} "
            f"variance={record['variance']:14.4f} "
            f"median={record['median']:12.4f}"
        )

    print(
        "\nAnalysis uses train and validation only."
    )
    print(
        "No model fitting or held-out test evaluation performed."
    )


if __name__ == "__main__":
    main()
