
"""Compare BuyerPulse baselines on identical validation snapshots.

Usage:
    python -m scripts.compare_baselines

No customer-level predictions are exported.
The held-out test partition is not evaluated.
"""

from pathlib import Path

import pandas as pd

from src.evaluate import compare_classifiers
from src.model import FEATURE_COLUMNS
from src.train import (
    train_decision_tree,
    train_knn,
    train_logistic_regression,
)


DATASET_PATH = Path("data/processed/buyerpulse_training.csv")

MODEL_TRAINERS = {
    "logistic_regression": train_logistic_regression,
    "knn": train_knn,
    "decision_tree": train_decision_tree,
}


def compare_baselines(dataset: pd.DataFrame) -> pd.DataFrame:
    """Train baselines and compare probabilities on validation."""
    if "partition" not in dataset.columns:
        raise ValueError("Missing partition column.")

    validation = dataset.loc[
        dataset["partition"].eq("validation")
    ].copy()

    score_columns = []

    for name, trainer in MODEL_TRAINERS.items():
        model, _ = trainer(dataset)

        positive_class_index = list(model.classes_).index(1)

        validation[name] = model.predict_proba(
            validation.loc[:, list(FEATURE_COLUMNS)]
        )[:, positive_class_index]

        score_columns.append(name)

    return compare_classifiers(
        validation_frame=validation,
        score_columns=score_columns,
        threshold=0.5,
    )


def main():
    """Run the official baseline comparison."""
    dataset = pd.read_csv(DATASET_PATH)

    results = compare_baselines(dataset)

    columns = [
        "model",
        "samples",
        "average_precision",
        "roc_auc",
        "precision",
        "recall",
        "f1",
        "fp",
        "fn",
    ]

    print("\n=== BUYERPULSE OFFICIAL BASELINE COMPARISON ===")
    print("Partition: validation")
    print("Primary metric: average_precision")

    print("\n")
    print(
        results[columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    print("\nNo held-out test predictions were evaluated.")


if __name__ == "__main__":
    main()
