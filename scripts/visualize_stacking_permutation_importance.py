"""Visualize documented validation-only Stacking permutation importance.

Reads the existing experiment CSV.
Does not load model data, fit models, or compute predictions.
"""

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.model import FEATURE_COLUMNS


INPUT_PATH = Path(
    "reports/tables/stacking_permutation_importance.csv"
)
OUTPUT_PATH = Path(
    "reports/figures/eda/stacking_permutation_importance.png"
)

FEATURE_LABELS = {
    "recency_days": "Recency (days)",
    "frequency": "Purchase frequency",
    "monetary": "Monetary value",
    "average_order_value": "Average order value",
    "avg_days_between_orders": "Days between orders",
    "purchase_frequency_30d": "Purchases in last 30 days",
    "unique_products": "Unique products",
}


def load_importance_results(path=INPUT_PATH):
    """Read and validate the seven-feature importance CSV."""
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))

    if len(records) != len(FEATURE_COLUMNS):
        raise ValueError("Expected exactly seven feature records")

    if {r["feature"] for r in records} != set(FEATURE_COLUMNS):
        raise ValueError("Feature coverage is incomplete")

    if [int(r["rank"]) for r in records] != list(range(1, 8)):
        raise ValueError("Feature ranks must be consecutive")

    parsed = []

    for row in records:
        if row["evaluation_partition"] != "validation":
            raise ValueError("Only validation results are allowed")

        if int(row["repeats"]) != 5:
            raise ValueError("Expected five permutation repeats")

        mean = float(row["mean_ap_decrease"])
        std = float(row["std_ap_decrease"])
        baseline = float(row["baseline_average_precision"])

        if not all(math.isfinite(v) for v in (mean, std, baseline)):
            raise ValueError("Importance metrics must be finite")

        if std < 0:
            raise ValueError("Standard deviation cannot be negative")

        if not 0 <= baseline <= 1:
            raise ValueError("Invalid baseline Average Precision")

        parsed.append({
            "feature": row["feature"],
            "mean_ap_decrease": mean,
            "std_ap_decrease": std,
            "baseline_average_precision": baseline,
        })

    if len({
        r["baseline_average_precision"]
        for r in parsed
    }) != 1:
        raise ValueError("Baseline AP must be consistent")

    means = [r["mean_ap_decrease"] for r in parsed]

    if means != sorted(means, reverse=True):
        raise ValueError("Feature rows must be ranked by AP decrease")

    return parsed


def create_importance_figure(records, output_path=OUTPUT_PATH):
    """Save a horizontal importance chart with SD error bars."""
    if len(records) != len(FEATURE_COLUMNS):
        raise ValueError("Expected seven feature records")

    # Reverse ranked records so the most important appears at the top.
    plotted = list(reversed(records))

    labels = [
        FEATURE_LABELS[r["feature"]]
        for r in plotted
    ]
    means = np.asarray([
        r["mean_ap_decrease"]
        for r in plotted
    ], dtype=float)
    stds = np.asarray([
        r["std_ap_decrease"]
        for r in plotted
    ], dtype=float)

    if not np.isfinite(means).all():
        raise ValueError("Importance means must be finite")

    if not np.isfinite(stds).all() or np.any(stds < 0):
        raise ValueError("Importance deviations must be valid")

    positions = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(11, 5.8))

    ax.barh(
        positions,
        means,
        xerr=stds,
        height=0.65,
        color="#5477a8",
        edgecolor="white",
        linewidth=0.7,
        error_kw={
            "ecolor": "#333333",
            "capsize": 4,
            "elinewidth": 1.3,
        },
    )

    ax.set_yticks(positions, labels)
    ax.axvline(0, color="#555555", linewidth=0.9)
    ax.set_xlabel("Mean validation Average Precision decrease")
    ax.set_title(
        "BuyerPulse — Chronological Stacking Feature Importance",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )

    ax.grid(axis="x", alpha=0.18)
    ax.set_axisbelow(True)

    # Allow space for labels, including any negative values.
    minimum = float(np.min(means - stds))
    maximum = float(np.max(means + stds))
    span = max(maximum - minimum, 0.01)

    ax.set_xlim(
        min(0, minimum - 0.08 * span),
        maximum + 0.24 * span,
    )

    for position, (mean, std) in enumerate(zip(means, stds)):
        ax.text(
            mean + std + 0.012 * span,
            position,
            f"{mean:+.4f}",
            va="center",
            ha="left",
            fontsize=9,
        )

    baseline_ap = records[0]["baseline_average_precision"]

    fig.text(
        0.5,
        0.025,
        (
            f"Baseline validation AP = {baseline_ap:.6f} | "
            "5 shuffles per feature | Error bars: ±1 SD | "
            "Validation only"
        ),
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=(0, 0.06, 1, 1))

    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)
    return output_path


def main():
    records = load_importance_results()
    output = create_importance_figure(records)

    print("=== STACKING IMPORTANCE VISUALIZATION ===")
    print(f"Output: {output}")
    print(f"Features: {len(records)}")
    print(
        f"Baseline AP: "
        f"{records[0]['baseline_average_precision']:.6f}"
    )
    print("Error bars: one standard deviation.")
    print("Validation results only.")
    print("No model training or held-out test evaluation.")


if __name__ == "__main__":
    main()
