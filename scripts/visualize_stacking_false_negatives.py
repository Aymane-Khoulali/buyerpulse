"""Create report figures from validation-only Stacking diagnostics.

Reads existing aggregate CSV tables; never fits models, accesses
customer-level predictions, or evaluates the held-out test.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


TABLE_DIR = Path("reports/tables")
FIGURE_DIR = Path("reports/figures/eda")

FROZEN_THRESHOLD = 0.50

FEATURE_LABELS = {
    "recency_days": "Recency (days)",
    "frequency": "Order frequency",
    "monetary": "Monetary value",
    "average_order_value": "Average order value",
    "avg_days_between_orders": "Days between orders",
    "purchase_frequency_30d": "Purchases, last 30 days",
    "unique_products": "Unique products",
}


def load_table(filename, required_columns, expected_rows):
    path = TABLE_DIR / filename

    if not path.is_file():
        raise FileNotFoundError(path)

    frame = pd.read_csv(path)

    missing = set(required_columns) - set(frame.columns)

    if missing:
        raise ValueError(
            f"{filename}: missing columns {sorted(missing)}"
        )

    if len(frame) != expected_rows:
        raise ValueError(
            f"{filename}: expected {expected_rows} rows"
        )

    if not frame["evaluation_partition"].eq(
        "validation"
    ).all():
        raise ValueError(
            f"{filename}: non-validation records"
        )

    return frame


def plot_score_distribution(frame, output_path):
    """Show positive snapshots missed in each score band."""
    frame = frame.sort_values("score_lower").copy()

    counts = frame["actual_positives"].to_numpy(dtype=int)
    negatives = frame["actual_negatives"].to_numpy(dtype=int)
    lower = frame["score_lower"].to_numpy(dtype=float)
    upper = frame["score_upper"].to_numpy(dtype=float)

    if (
        np.any(counts < 0)
        or np.any(negatives < 0)
        or not np.isfinite(lower).all()
        or not np.isfinite(upper).all()
    ):
        raise ValueError("Invalid score-band values")

    if counts.sum() != 2715 or negatives.sum() != 6823:
        raise ValueError("Validation class totals mismatch")

    missed = counts[upper <= FROZEN_THRESHOLD]

    if missed.sum() != 1686:
        raise ValueError("Frozen false-negative total mismatch")

    labels = [
        f"{lo:.1f}–{hi:.1f}"
        for lo, hi in zip(lower, upper)
    ]

    colors = [
        "#bb6a52" if hi <= FROZEN_THRESHOLD else "#6481a9"
        for hi in upper
    ]

    fig, ax = plt.subplots(figsize=(12, 5.5))

    positions = np.arange(len(frame))

    ax.bar(
        positions,
        counts,
        color=colors,
        edgecolor="white",
        linewidth=0.7,
    )

    ax.axvline(
        4.5,
        color="#333333",
        linestyle="--",
        linewidth=1.5,
        label="Frozen threshold = 0.50",
    )

    for x, count in zip(positions, counts):
        ax.text(
            x,
            count + 8,
            str(count),
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_xticks(positions, labels, rotation=35, ha="right")
    ax.set_xlabel("Predicted repeat-purchase probability band")
    ax.set_ylabel("Actual repeat-purchase snapshots")
    ax.set_title(
        "BuyerPulse — Where Repeat Purchasers Are Missed",
        fontsize=14,
        fontweight="bold",
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.set_ylim(0, max(counts) * 1.18)

    fig.text(
        0.5,
        0.015,
        "Red: missed actual positives | "
        "Blue: correctly identified actual positives | "
        "Validation only",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=(0, 0.05, 1, 1))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    return output_path


def plot_positive_profiles(frame, output_path):
    """Compare medians for missed and detected repeat purchases."""
    required_groups = {"false_negative", "true_positive"}

    if set(frame["group"]) != required_groups:
        raise ValueError("Unexpected classification groups")

    if set(frame["feature"]) != set(FEATURE_LABELS):
        raise ValueError("Unexpected feature coverage")

    if frame.duplicated(["group", "feature"]).any():
        raise ValueError("Duplicate profile records")

    if not np.isfinite(
        frame["median"].to_numpy(dtype=float)
    ).all():
        raise ValueError("Profile medians must be finite")

    ordered_features = list(FEATURE_LABELS)

    fig, axes = plt.subplots(
        4, 2,
        figsize=(12, 12),
    )

    for ax, feature in zip(axes.flat, ordered_features):
        subset = frame.loc[frame["feature"].eq(feature)]

        fn = subset.loc[
            subset["group"].eq("false_negative"),
            "median",
        ]

        tp = subset.loc[
            subset["group"].eq("true_positive"),
            "median",
        ]

        if len(fn) != 1 or len(tp) != 1:
            raise ValueError("Incomplete profile comparison")

        values = [float(fn.iloc[0]), float(tp.iloc[0])]

        ax.bar(
            ["Missed (FN)", "Detected (TP)"],
            values,
            color=["#bb6a52", "#6481a9"],
            width=0.6,
        )

        ax.set_title(FEATURE_LABELS[feature], fontsize=11)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)

        for index, value in enumerate(values):
            ax.text(
                index,
                value,
                f"{value:,.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

        ax.set_ylim(
            0,
            max(values) * 1.2 if max(values) > 0 else 1,
        )

    axes.flat[-1].axis("off")

    fig.suptitle(
        "BuyerPulse — Missed vs Detected Repeat Purchasers",
        fontsize=15,
        fontweight="bold",
    )

    fig.text(
        0.5,
        0.015,
        "Feature medians | Frozen threshold = 0.50 | "
        "Validation snapshots only",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    return output_path


def plot_threshold_scenarios(frame, output_path):
    """Show validation precision, recall and error-count trade-offs."""
    frame = frame.sort_values("threshold").copy()

    thresholds = frame["threshold"].to_numpy(dtype=float)
    precision = frame["precision"].to_numpy(dtype=float)
    recall = frame["recall"].to_numpy(dtype=float)
    false_negatives = frame["fn"].to_numpy(dtype=int)
    false_positives = frame["fp"].to_numpy(dtype=int)

    if (
        not np.isfinite(thresholds).all()
        or not np.isfinite(precision).all()
        or not np.isfinite(recall).all()
        or np.any((precision < 0) | (precision > 1))
        or np.any((recall < 0) | (recall > 1))
        or np.any(false_negatives < 0)
        or np.any(false_positives < 0)
    ):
        raise ValueError("Invalid threshold scenario values")

    frozen_rows = frame.loc[
        np.isclose(frame["threshold"], FROZEN_THRESHOLD)
    ]

    if len(frozen_rows) != 1:
        raise ValueError("Missing unique frozen threshold")

    frozen = frozen_rows.iloc[0]

    if (
        int(frozen["fn"]) != 1686
        or int(frozen["fp"]) != 357
        or frozen["scenario_type"] != "frozen"
    ):
        raise ValueError("Frozen scenario mismatch")

    fig, (ax1, ax2) = plt.subplots(
        1, 2,
        figsize=(13, 5),
    )

    ax1.plot(
        thresholds, precision,
        marker="o", label="Precision", linewidth=2,
    )
    ax1.plot(
        thresholds, recall,
        marker="s", label="Recall", linewidth=2,
    )
    ax1.set_ylim(0, 1)
    ax1.set_ylabel("Score")
    ax1.set_xlabel("Exploratory threshold")
    ax1.set_title("Precision–Recall Trade-off")
    ax1.legend()

    ax2.plot(
        thresholds, false_negatives,
        marker="o", label="False negatives", linewidth=2,
    )
    ax2.plot(
        thresholds, false_positives,
        marker="s", label="False positives", linewidth=2,
    )
    ax2.set_ylabel("Snapshot count")
    ax2.set_xlabel("Exploratory threshold")
    ax2.set_title("Classification Errors")
    ax2.legend()

    for ax in (ax1, ax2):
        ax.axvline(
            FROZEN_THRESHOLD,
            color="#555555",
            linestyle="--",
            linewidth=1.4,
        )
        ax.grid(alpha=0.2)

    fig.suptitle(
        "BuyerPulse — Validation Threshold Sensitivity",
        fontsize=14,
        fontweight="bold",
    )

    fig.text(
        0.5,
        0.015,
        "Exploratory scenarios only. "
        "The original frozen threshold remains 0.50.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    return output_path


def main():
    score_bands = load_table(
        "stacking_validation_score_distribution.csv",
        [
            "score_lower", "score_upper",
            "actual_positives", "actual_negatives",
            "evaluation_partition",
        ],
        10,
    )

    profiles = load_table(
        "stacking_false_negative_profiles.csv",
        [
            "group", "feature", "median",
            "evaluation_partition",
        ],
        14,
    )

    scenarios = load_table(
        "stacking_validation_threshold_scenarios.csv",
        [
            "threshold", "precision", "recall",
            "fn", "fp", "scenario_type",
            "evaluation_partition",
        ],
        11,
    )

    outputs = [
        plot_score_distribution(
            score_bands,
            FIGURE_DIR / "stacking_false_negative_score_bands.png",
        ),
        plot_positive_profiles(
            profiles,
            FIGURE_DIR / "stacking_false_negative_profiles.png",
        ),
        plot_threshold_scenarios(
            scenarios,
            FIGURE_DIR / "stacking_threshold_sensitivity.png",
        ),
    ]

    print("=== STACKING FALSE-NEGATIVE VISUALIZATIONS ===")

    for path in outputs:
        print(f"Saved: {path}")

    print(f"\nFigures generated: {len(outputs)}")
    print("Validation only; no model training or test evaluation.")


if __name__ == "__main__":
    main()
