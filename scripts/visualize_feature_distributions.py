"""Create validation-safe BuyerPulse feature-distribution figures.

Uses chronological training and validation snapshots only.
All figures are descriptive; no model fitting or test evaluation.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.training_dataset import FEATURE_COLUMNS


DATASET_PATH = Path("data/processed/buyerpulse_training.csv")
OUTPUT_DIR = Path("reports/figures/eda")

PARTITIONS = ("train", "validation")
EXPECTED_COUNTS = {"train": 32873, "validation": 9538}

# Counts/monetary variables can be strongly right-skewed.
LOG_FEATURES = {
    "frequency",
    "monetary",
    "average_order_value",
    "avg_days_between_orders",
    "purchase_frequency_30d",
    "unique_products",
}

FEATURE_LABELS = {
    "recency_days": "Recency (days)",
    "frequency": "Historical order frequency",
    "monetary": "Historical monetary value",
    "average_order_value": "Average order value",
    "avg_days_between_orders": "Average days between orders",
    "purchase_frequency_30d": "Purchases during last 30 days",
    "unique_products": "Unique products purchased",
}


def validate_data(frame):
    """Reject incomplete or unsuitable development data."""
    required = {"partition", *FEATURE_COLUMNS}
    missing = required - set(frame.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    for partition, expected in EXPECTED_COUNTS.items():
        actual = int(frame["partition"].eq(partition).sum())
        if actual != expected:
            raise ValueError(
                f"{partition}: expected {expected} rows, "
                f"found {actual}"
            )

    development = frame.loc[
        frame["partition"].isin(PARTITIONS),
        ["partition", *FEATURE_COLUMNS],
    ].copy()

    for feature in FEATURE_COLUMNS:
        values = pd.to_numeric(
            development[feature], errors="raise"
        ).to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                f"{feature} contains non-finite values"
            )

        if feature in LOG_FEATURES and np.any(values < 0):
            raise ValueError(
                f"{feature} contains negative values"
            )

    return development


def display_values(feature, values):
    """Apply a documented transformation for plotting only."""
    array = np.asarray(values, dtype=float)

    if feature in LOG_FEATURES:
        if np.any(array < 0):
            raise ValueError("log1p requires nonnegative values")
        return np.log1p(array)

    return array


def create_feature_figure(frame, feature, output_dir):
    """Save one train-vs-validation two-panel histogram."""
    if feature not in FEATURE_COLUMNS:
        raise ValueError(f"Unknown feature: {feature}")

    values_by_partition = {}

    for partition in PARTITIONS:
        values = frame.loc[
            frame["partition"].eq(partition), feature
        ].to_numpy(dtype=float)

        if not len(values):
            raise ValueError(
                f"No observations for partition {partition}"
            )

        values_by_partition[partition] = display_values(
            feature, values
        )

    combined = np.concatenate(
        list(values_by_partition.values())
    )

    minimum = float(np.min(combined))
    maximum = float(np.max(combined))

    if minimum == maximum:
        edges = np.linspace(
            minimum - 0.5, maximum + 0.5, 31
        )
    else:
        edges = np.linspace(minimum, maximum, 41)

    fig, axes = plt.subplots(
        1, 2, figsize=(12, 4.8), sharex=True, sharey=True
    )

    for ax, partition in zip(axes, PARTITIONS):
        values = values_by_partition[partition]
        mean = float(np.mean(values))
        median = float(np.median(values))

        ax.hist(
            values,
            bins=edges,
            density=True,
            color="#5477a8",
            alpha=0.85,
            edgecolor="white",
            linewidth=0.35,
        )

        ax.axvline(
            mean,
            color="#bc6c25",
            linestyle="--",
            linewidth=1.6,
            label="Mean",
        )

        ax.axvline(
            median,
            color="#207d69",
            linestyle=":",
            linewidth=1.8,
            label="Median",
        )

        ax.set_title(
            f"{partition.title()} (n={len(values):,})"
        )
        ax.set_ylabel("Probability density")
        ax.grid(axis="y", alpha=0.2)
        ax.legend(fontsize=9)

    label = FEATURE_LABELS.get(feature, feature)
    transformed = feature in LOG_FEATURES

    axes[0].set_xlabel(
        "log(1 + original feature value)"
        if transformed else label
    )
    axes[1].set_xlabel(
        "log(1 + original feature value)"
        if transformed else label
    )

    fig.suptitle(
        f"{label} — training vs validation",
        fontsize=14,
        fontweight="bold",
    )

    if transformed:
        fig.text(
            0.5,
            0.015,
            "Displayed on a log1p scale; source data "
            "and descriptive statistics remain untransformed.",
            ha="center",
            fontsize=9,
        )

    fig.tight_layout(rect=(0, 0.045, 1, 0.95))

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"feature_distribution_{feature}.png"

    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    return path


def main():
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(DATASET_PATH)

    columns = ["partition", *FEATURE_COLUMNS]

    dataset = pd.read_csv(
        DATASET_PATH, usecols=columns
    )
    development = validate_data(dataset)

    print("=== BUYERPULSE FEATURE DISTRIBUTIONS ===")

    for feature in FEATURE_COLUMNS:
        output = create_feature_figure(
            development,
            feature,
            OUTPUT_DIR,
        )
        print(f"Saved: {output}")

    print(f"\nFigures generated: {len(FEATURE_COLUMNS)}")
    print("Train and validation only.")
    print("No model fitting or held-out test evaluation.")


if __name__ == "__main__":
    main()
