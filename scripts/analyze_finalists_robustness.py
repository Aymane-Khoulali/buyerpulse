
"""Monthly validation robustness for BuyerPulse's top three models.

Models:
- Chronological Stacking
- Random Forest
- XGBoost

Training uses only the chronological train partition.

Only April and May 2011 validation observations are
evaluated.

No embargo or held-out test predictions are generated.

No customer-level predictions or identifiers are exported.

Run:
    python -m scripts.analyze_finalists_robustness
"""

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.analyze_temporal_robustness import (
    EXPECTED_MONTHS,
    prepare_validation,
)
from src.evaluate import evaluate_binary_classifier
from src.model import FEATURE_COLUMNS, TARGET_COLUMN
from src.stacking import train_stacking
from src.train import train_random_forest
from src.xgboost_model import train_xgboost


DATASET_PATH = Path(
    "data/processed/buyerpulse_training.csv"
)

FINALIST_TRAINERS = {
    "chronological_stacking": train_stacking,
    "random_forest": train_random_forest,
    "xgboost": train_xgboost,
}


def analyze_finalists_robustness(
    dataset: pd.DataFrame,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Evaluate finalist models by validation month.

    Return aggregate metrics only.

    No customer IDs or individual prediction scores
    are included in the returned DataFrame.
    """

    if (
        isinstance(threshold, (bool, np.bool_))
        or not isinstance(
            threshold,
            (int, float, np.number),
        )
        or not np.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise ValueError(
            "Threshold must be between 0 and 1."
        )

    validation = prepare_validation(dataset)

    X_validation = validation.loc[
        :,
        list(FEATURE_COLUMNS),
    ]

    results = []

    for model_name, trainer in FINALIST_TRAINERS.items():
        # Every trainer fits on the training partition
        # and performs validation-only evaluation.
        model, _ = trainer(dataset)

        positive_index = list(
            model.classes_
        ).index(1)

        scores = model.predict_proba(
            X_validation
        )[:, positive_index]

        for month in EXPECTED_MONTHS:
            mask = validation[
                "month"
            ].eq(month).to_numpy()

            labels_month = validation.loc[
                mask,
                TARGET_COLUMN,
            ].to_numpy()

            scores_month = scores[mask]

            metrics = evaluate_binary_classifier(
                y_true=labels_month,
                y_score=scores_month,
                threshold=threshold,
            )

            results.append(
                {
                    "model": model_name,
                    "month": month,
                    "samples": metrics["samples"],
                    "positives": metrics["positives"],
                    "negatives": metrics["negatives"],
                    "positive_rate": metrics[
                        "positive_prevalence"
                    ],
                    "average_precision": metrics[
                        "average_precision"
                    ],
                    "ap_above_reference": (
                        metrics["average_precision"]
                        - metrics["positive_prevalence"]
                    ),
                    "roc_auc": metrics["roc_auc"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1": metrics["f1"],
                    "tn": metrics["tn"],
                    "fp": metrics["fp"],
                    "fn": metrics["fn"],
                    "tp": metrics["tp"],
                    "threshold": metrics["threshold"],
                }
            )

    return (
        pd.DataFrame(results)
        .sort_values(
            ["model", "month"]
        )
        .reset_index(drop=True)
    )


def main():
    """Run the reproducible finalist robustness analysis."""

    dataset = pd.read_csv(DATASET_PATH)

    results = analyze_finalists_robustness(
        dataset
    )

    display_columns = [
        "model",
        "month",
        "samples",
        "positive_rate",
        "average_precision",
        "ap_above_reference",
        "roc_auc",
        "precision",
        "recall",
        "f1",
        "fp",
        "fn",
    ]

    print(
        "\n=== BUYERPULSE PHASE 9: "
        "FINALIST TEMPORAL ROBUSTNESS ==="
    )

    print("Models: Stacking, Random Forest, XGBoost")
    print("Evaluation: April and May 2011")
    print("Training partition: train only")
    print("Classification threshold: 0.5")

    print("\n=== MONTHLY RESULTS ===")
    print(
        results[
            display_columns
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    print("\n=== MONTHLY AP COMPARISON ===")

    comparison = results.pivot(
        index="model",
        columns="month",
        values="average_precision",
    )

    comparison["may_minus_april"] = (
        comparison["2011-05"]
        - comparison["2011-04"]
    )

    print(
        comparison.to_string(
            float_format=lambda value: f"{value:.6f}"
        )
    )

    print("\n=== DATA INTEGRITY ===")
    print("Training-only fitting: YES")
    print("Validation-only evaluation: YES")
    print("Embargo predictions: NONE")
    print("Held-out test predictions: NONE")
    print("Customer-level exports: NONE")


if __name__ == "__main__":
    main()
