"""Validation-only monthly robustness analysis for BuyerPulse.

Run:
    python -m scripts.analyze_temporal_robustness

Models are fitted using the existing baseline training functions.
Only April and May 2011 validation observations are predicted.

No individual predictions or customer identifiers are exported.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluate import evaluate_binary_classifier
from src.model import FEATURE_COLUMNS, TARGET_COLUMN
from src.train import (
    train_decision_tree,
    train_knn,
    train_logistic_regression,
)


DATASET_PATH = Path("data/processed/buyerpulse_training.csv")

EXPECTED_MONTHS = ("2011-04", "2011-05")

MODEL_TRAINERS = {
    "logistic_regression": train_logistic_regression,
    "decision_tree": train_decision_tree,
    "knn": train_knn,
}


def prepare_validation(dataset: pd.DataFrame) -> pd.DataFrame:
    """Extract and validate April/May validation observations."""
    required = {
        "Customer ID",
        "ObservationDate",
        "partition",
        TARGET_COLUMN,
        *FEATURE_COLUMNS,
    }

    missing = required - set(dataset.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    validation = dataset.loc[
        dataset["partition"].eq("validation")
    ].copy()

    if validation.empty:
        raise ValueError("Validation partition is empty.")

    if validation[
        ["Customer ID", "ObservationDate"]
    ].isna().any().any():
        raise ValueError("Missing validation snapshot keys.")

    if validation.duplicated(
        ["Customer ID", "ObservationDate"]
    ).any():
        raise ValueError("Duplicate validation snapshot keys.")

    validation["ObservationDate"] = pd.to_datetime(
        validation["ObservationDate"],
        errors="raise",
    )

    validation["month"] = (
        validation["ObservationDate"]
        .dt.strftime("%Y-%m")
    )

    observed_months = set(validation["month"])

    if observed_months != set(EXPECTED_MONTHS):
        raise ValueError(
            "Expected exactly April and May 2011 validation "
            f"months; observed: {sorted(observed_months)}"
        )

    if (
        validation[TARGET_COLUMN].isna().any()
        or not validation[TARGET_COLUMN].isin([0, 1]).all()
    ):
        raise ValueError("Validation targets must be binary.")

    for month in EXPECTED_MONTHS:
        subset = validation.loc[
            validation["month"].eq(month)
        ]

        if subset[TARGET_COLUMN].nunique() != 2:
            raise ValueError(
                f"Both target classes are required in {month}."
            )

    for column in FEATURE_COLUMNS:
        if not pd.api.types.is_numeric_dtype(
            validation[column]
        ):
            raise ValueError(
                f"{column} must be numeric."
            )

    values = validation.loc[
        :, list(FEATURE_COLUMNS)
    ].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            "Validation features must be finite."
        )

    return validation


def analyze_temporal_robustness(
    dataset: pd.DataFrame,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Return aggregate monthly metrics for baseline models."""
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

    features = validation.loc[
        :, list(FEATURE_COLUMNS)
    ]

    results = []

    for model_name, trainer in MODEL_TRAINERS.items():
        # Existing trainer fits using the train partition only.
        model, _ = trainer(dataset)

        positive_class_index = list(
            model.classes_
        ).index(1)

        scores = model.predict_proba(
            features
        )[:, positive_class_index]

        # Predictions stay in memory; only aggregate
        # monthly metrics are returned.
        for month in EXPECTED_MONTHS:
            mask = validation["month"].eq(month)

            labels_month = validation.loc[
                mask, TARGET_COLUMN
            ].to_numpy()

            scores_month = scores[
                mask.to_numpy()
            ]

            metrics = evaluate_binary_classifier(
                y_true=labels_month,
                y_score=scores_month,
                threshold=threshold,
            )

            results.append({
                "model": model_name,
                "month": month,
                "samples": metrics["samples"],
                "positives": metrics["positives"],
                "negatives": metrics["negatives"],
                "positive_rate": metrics[
                    "positive_prevalence"
                ],
                "random_ap_reference": metrics[
                    "random_ap_reference"
                ],
                "average_precision": metrics[
                    "average_precision"
                ],
                "ap_above_reference": (
                    metrics["average_precision"]
                    - metrics["random_ap_reference"]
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
            })

    return (
        pd.DataFrame(results)
        .sort_values(["model", "month"])
        .reset_index(drop=True)
    )


def main():
    """Run the official monthly robustness analysis."""
    dataset = pd.read_csv(DATASET_PATH)

    results = analyze_temporal_robustness(dataset)

    columns = [
        "model",
        "month",
        "samples",
        "positive_rate",
        "random_ap_reference",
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
        "\n=== BUYERPULSE PHASE 7B: "
        "MONTHLY TEMPORAL ROBUSTNESS ==="
    )

    print("Partition: validation only")
    print("Months: April and May 2011")
    print("Decision threshold: 0.5")

    print(
        "\n",
        results[columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        ),
    )

    print(
        "\nOnly aggregate validation metrics were produced."
    )
    print(
        "No test or embargo predictions were evaluated."
    )


if __name__ == "__main__":
    main()
