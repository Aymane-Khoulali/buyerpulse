"""Generate aggregate behavioral error visualizations for BuyerPulse.

Run:
    python -m scripts.visualize_behavioral_errors

Plots only aggregated April/May 2011 validation results.
No customer-level predictions or identifiers are exported.
"""

from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.analyze_behavioral_errors import (
    DATASET_PATH,
    analyze_behavioral_errors,
)


OUTPUT_DIR = Path("docs/figures/phase7b")

MODEL_ORDER = [
    "logistic_regression",
    "decision_tree",
    "knn",
]

MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "knn": "KNN",
}

FEATURE_LABELS = {
    "recency_days": "Recency",
    "frequency": "Purchase Frequency",
    "monetary": "Monetary Value",
}

COLORS = {
    "logistic_regression": "#2563EB",
    "decision_tree": "#F59E0B",
    "knn": "#16A34A",
}


def _group_lower_bound(group):
    """Extract lower boundary for numeric interval ordering."""
    if group == "all":
        return float("-inf")

    match = re.match(
        r"^[\(\[]\s*([-+]?(?:\d+\.?\d*|\.\d+))",
        str(group),
    )

    if match is None:
        raise ValueError(f"Unrecognized group interval: {group}")

    return float(match.group(1))


def _format_group_label(group):
    """Format interval boundaries for readable chart labels."""
    if group == "all":
        return "All observations"

    interval = str(group)

    if (
        len(interval) < 5
        or interval[0] not in "(["
        or interval[-1] not in ")]"
    ):
        raise ValueError(f"Invalid interval: {group}")

    try:
        lower, upper = interval[1:-1].split(",", 1)
        lower_value = float(lower.strip())
        upper_value = float(upper.strip())
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"Invalid interval: {group}"
        ) from exc

    if not np.isfinite([lower_value, upper_value]).all():
        raise ValueError("Interval boundaries must be finite.")

    return (
        f"{lower_value:,.0f}–{upper_value:,.0f}"
    )


def plot_behavioral_feature(
    results: pd.DataFrame,
    feature: str,
    output_dir: Path,
) -> Path:
    """Plot aggregate FP/FN rates for one behavioral feature."""
    if feature not in FEATURE_LABELS:
        raise ValueError(f"Unsupported feature: {feature}")

    required = {
        "model",
        "period",
        "feature",
        "group",
        "samples",
        "false_positive_rate",
        "false_negative_rate",
    }

    missing = required - set(results.columns)

    if missing:
        raise ValueError(
            f"Missing aggregate columns: {sorted(missing)}"
        )

    subset = results.loc[
        results["period"].eq("combined")
        & results["feature"].eq(feature)
    ].copy()

    if subset.empty:
        raise ValueError(
            f"No combined validation data for {feature}."
        )

    if set(subset["model"]) != set(MODEL_ORDER):
        raise ValueError("Missing or unexpected models.")

    groups = sorted(
        subset["group"].unique(),
        key=_group_lower_bound,
    )

    expected_pairs = {
        (model, group)
        for model in MODEL_ORDER
        for group in groups
    }

    observed_pairs = list(
        subset[["model", "group"]]
        .itertuples(index=False, name=None)
    )

    if (
        len(observed_pairs) != len(expected_pairs)
        or set(observed_pairs) != expected_pairs
    ):
        raise ValueError(
            "Expected one aggregate row per model and group."
        )

    # Compare group sample counts across models.
    # Every baseline must use identical validation observations.
    counts = subset.pivot(
        index="group",
        columns="model",
        values="samples",
    )

    if not counts.nunique(axis=1).eq(1).all():
        raise ValueError(
            "Model group sample counts are inconsistent."
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    positions = np.arange(len(groups))
    width = 0.25

    fig, axes = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(12, 9),
        sharex=True,
    )

    measures = [
        (
            "false_negative_rate",
            "False-Negative Rate",
            axes[0],
        ),
        (
            "false_positive_rate",
            "False-Positive Rate",
            axes[1],
        ),
    ]

    for metric, title, ax in measures:
        for index, model_name in enumerate(MODEL_ORDER):
            model_data = (
                subset.loc[
                    subset["model"].eq(model_name)
                ]
                .set_index("group")
                .loc[groups]
            )

            rates = (
                model_data[metric].to_numpy(dtype=float)
                * 100
            )

            if (
                not np.isfinite(rates).all()
                or ((rates < 0) | (rates > 100)).any()
            ):
                plt.close(fig)
                raise ValueError(
                    f"Invalid {metric} for {model_name}."
                )

            offset = (
                index - (len(MODEL_ORDER) - 1) / 2
            ) * width

            ax.bar(
                positions + offset,
                rates,
                width=width,
                label=MODEL_LABELS[model_name],
                color=COLORS[model_name],
            )

        ax.set_title(title)
        ax.set_ylabel("Rate (%)")
        ax.set_ylim(0, 105)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.legend(fontsize=9)

    display_groups = [
        _format_group_label(group)
        for group in groups
    ]

    axes[-1].set_xticks(
        positions,
        display_groups,
        rotation=0,
        ha="center",
    )

    axes[-1].set_xlabel(
        f"{FEATURE_LABELS[feature]} — "
        "Historical Feature Intervals"
    )

    fig.suptitle(
        "BuyerPulse — "
        f"{FEATURE_LABELS[feature]} Error Analysis\n"
        "Combined Validation | Threshold 0.5",
        fontsize=14,
        fontweight="bold",
    )

    fig.tight_layout()

    output_path = output_dir / (
        f"{feature}_error_rates.png"
    )

    fig.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)

    return output_path


def main():
    """Regenerate behavioral error charts from validation data."""
    dataset = pd.read_csv(DATASET_PATH)

    results = analyze_behavioral_errors(
        dataset=dataset,
        threshold=0.5,
        n_bins=4,
    )

    print(
        "\n=== BUYERPULSE PHASE 7B: "
        "BEHAVIORAL VISUALIZATIONS ==="
    )

    for feature in FEATURE_LABELS:
        output_path = plot_behavioral_feature(
            results,
            feature,
            OUTPUT_DIR,
        )

        print(f"Saved: {output_path}")

    print("\nSource: Combined validation only.")
    print("No customer-level predictions exported.")


if __name__ == "__main__":
    main()
