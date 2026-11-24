"""Validation-only behavioral error analysis for BuyerPulse.

Run:
    python -m scripts.analyze_behavioral_errors

Examines false positives and false negatives by historical
recency, frequency, and monetary behavior.

Predictions remain in memory. Only aggregate summaries
are returned and displayed.

No test or embargo predictions are generated.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.analyze_temporal_robustness import (
    MODEL_TRAINERS,
    prepare_validation,
)
from src.evaluate import (
    ERROR_FEATURES,
    error_analysis_summary,
    evaluate_binary_classifier,
)
from src.model import FEATURE_COLUMNS, TARGET_COLUMN


DATASET_PATH = Path("data/processed/buyerpulse_training.csv")

MONTHS = ("2011-04", "2011-05")


def analyze_behavioral_errors(
    dataset: pd.DataFrame,
    threshold: float = 0.5,
    n_bins: int = 4,
) -> pd.DataFrame:
    """Return aggregated validation-only behavioral errors.

    Group boundaries are calculated separately for each
    analysis period. They should not be treated as identical
    across April, May, and the combined validation period.
    """
    validation = prepare_validation(dataset)

    results = []

    for model_name, trainer in MODEL_TRAINERS.items():
        model, _ = trainer(dataset)

        positive_class_index = list(
            model.classes_
        ).index(1)

        scores = model.predict_proba(
            validation.loc[:, list(FEATURE_COLUMNS)]
        )[:, positive_class_index]

        if len(scores) != len(validation):
            raise ValueError(
                "Prediction count does not match validation rows."
            )

        # Temporary predictions remain in memory only.
        predicted_frame = validation.copy()
        predicted_frame["model_score"] = scores

        periods = {
            "combined": predicted_frame,
            "2011-04": predicted_frame.loc[
                predicted_frame["month"].eq("2011-04")
            ].copy(),
            "2011-05": predicted_frame.loc[
                predicted_frame["month"].eq("2011-05")
            ].copy(),
        }

        for period_name, frame in periods.items():
            metrics = evaluate_binary_classifier(
                frame[TARGET_COLUMN],
                frame["model_score"],
                threshold=threshold,
            )

            summary = error_analysis_summary(
                validation_frame=frame,
                score_column="model_score",
                threshold=threshold,
                n_bins=n_bins,
            )

            # Each feature must account for every observation
            # and every FP/FN exactly once.
            for feature in ERROR_FEATURES:
                subset = summary.loc[
                    summary["feature"].eq(feature)
                ]

                if subset["samples"].sum() != len(frame):
                    raise ValueError(
                        f"Sample reconciliation failed: "
                        f"{model_name}, {period_name}, {feature}"
                    )

                if (
                    subset["false_positives"].sum()
                    != metrics["fp"]
                ):
                    raise ValueError(
                        f"FP reconciliation failed: "
                        f"{model_name}, {period_name}, {feature}"
                    )

                if (
                    subset["false_negatives"].sum()
                    != metrics["fn"]
                ):
                    raise ValueError(
                        f"FN reconciliation failed: "
                        f"{model_name}, {period_name}, {feature}"
                    )

            summary.insert(0, "period", period_name)
            summary.insert(0, "model", model_name)

            results.append(summary)

    output = pd.concat(results, ignore_index=True)

    # Permit only aggregate fields in returned results.
    allowed_columns = [
        "model",
        "period",
        "feature",
        "group",
        "samples",
        "actual_positives",
        "false_positives",
        "false_negatives",
        "actual_negatives",
        "false_positive_rate",
        "false_negative_rate",
    ]

    return output.loc[:, allowed_columns]


def main():
    """Run reproducible aggregate behavioral analysis."""
    dataset = pd.read_csv(DATASET_PATH)

    results = analyze_behavioral_errors(dataset)

    print(
        "\n=== BUYERPULSE PHASE 7B: "
        "BEHAVIORAL ERROR ANALYSIS ==="
    )

    print("Partition: validation only")
    print("Models: Logistic Regression, Decision Tree, KNN")
    print("Periods: combined, April 2011, May 2011")
    print("Features: recency, frequency, monetary")
    print("Threshold: 0.5")
    print("Requested quantile groups per feature: 4")

    for model_name in MODEL_TRAINERS:
        print("\n" + "=" * 65)
        print(f"MODEL: {model_name}")
        print("=" * 65)

        for period in ("combined", *MONTHS):
            subset = results.loc[
                results["model"].eq(model_name)
                & results["period"].eq(period)
            ]

            print(f"\nPERIOD: {period}")

            columns = [
                "feature",
                "group",
                "samples",
                "actual_positives",
                "false_positives",
                "false_negatives",
                "false_positive_rate",
                "false_negative_rate",
            ]

            print(
                subset[columns].to_string(
                    index=False,
                    float_format=lambda x: f"{x:.4f}",
                )
            )

    print("\n=== SAFETY AND REPRODUCIBILITY ===")
    print("Only aggregated validation statistics displayed.")
    print("No customer-level predictions exported.")
    print("Test and embargo predictions excluded.")


if __name__ == "__main__":
    main()
