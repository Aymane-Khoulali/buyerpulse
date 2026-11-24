"""Generate aggregate Phase 7B temporal robustness visualizations.

Run:
    python -m scripts.visualize_phase7b

Only aggregate validation metrics are plotted.
No customer-level predictions or identifiers are saved.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.analyze_temporal_robustness import (
    DATASET_PATH,
    EXPECTED_MONTHS,
    analyze_temporal_robustness,
)


OUTPUT_DIR = Path("docs/figures/phase7b")

MODEL_ORDER = [
    "logistic_regression",
    "decision_tree",
    "knn",
]

MODEL_LABELS = [
    "Logistic Regression",
    "Decision Tree",
    "KNN",
]


def plot_monthly_average_precision(
    results: pd.DataFrame,
    output_dir: Path,
) -> Path:
    """Save a grouped AP chart with monthly prevalence references."""
    required = {
        "model",
        "month",
        "average_precision",
        "random_ap_reference",
    }

    if required - set(results.columns):
        raise ValueError("Missing monthly evaluation columns.")

    expected_pairs = {
        (model, month)
        for model in MODEL_ORDER
        for month in EXPECTED_MONTHS
    }

    observed_pairs = list(
        results[["model", "month"]]
        .itertuples(index=False, name=None)
    )

    if (
        len(observed_pairs) != len(expected_pairs)
        or set(observed_pairs) != expected_pairs
    ):
        raise ValueError(
            "Expected exactly one row per baseline and month."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    positions = np.arange(len(MODEL_ORDER))
    width = 0.34

    fig, ax = plt.subplots(figsize=(10, 6))

    colors = ["#2563EB", "#F59E0B"]

    for index, month in enumerate(EXPECTED_MONTHS):
        subset = (
            results.loc[results["month"].eq(month)]
            .set_index("model")
            .loc[MODEL_ORDER]
        )

        values = subset[
            "average_precision"
        ].to_numpy(dtype=float)

        reference = subset[
            "random_ap_reference"
        ].to_numpy(dtype=float)

        if (
            not np.isfinite(values).all()
            or not np.isfinite(reference).all()
            or ((values < 0) | (values > 1)).any()
            or ((reference < 0) | (reference > 1)).any()
            or not np.allclose(reference, reference[0])
        ):
            plt.close(fig)
            raise ValueError("Invalid monthly AP values.")

        offset = (index - 0.5) * width

        bars = ax.bar(
            positions + offset,
            values,
            width=width,
            label=month,
            color=colors[index],
        )

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=3,
            fontsize=9,
        )

        ax.axhline(
            reference[0],
            color=colors[index],
            linestyle="--",
            linewidth=1.2,
            alpha=0.7,
            label=f"{month} random AP reference",
        )

    ax.set_xticks(positions, MODEL_LABELS)
    ax.set_ylim(0, 0.8)
    ax.set_ylabel("Average Precision")
    ax.set_title(
        "BuyerPulse — Monthly Validation Average Precision"
    )

    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(fontsize=9)

    fig.tight_layout()

    output_path = (
        output_dir / "monthly_average_precision.png"
    )

    fig.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)

    return output_path


def main():
    """Regenerate the aggregate monthly AP visualization."""
    dataset = pd.read_csv(DATASET_PATH)

    results = analyze_temporal_robustness(dataset)

    output_path = plot_monthly_average_precision(
        results,
        OUTPUT_DIR,
    )

    print("=== BUYERPULSE PHASE 7B VISUALIZATION ===")
    print(f"Saved: {output_path}")
    print("Source: April/May 2011 validation only")
    print("No customer-level predictions exported.")


if __name__ == "__main__":
    main()
