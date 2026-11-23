
"""Run BuyerPulse's fixed chronological hyperparameter search.

Usage:
    python -m scripts.run_tuning

Prints aggregate validation results only.
Does not export customer-level predictions or evaluate test data.
"""

from pathlib import Path

import pandas as pd

from src.tuning import run_tuning, select_best_per_model


DATASET_PATH = Path("data/processed/buyerpulse_training.csv")


def main():
    """Run and display the controlled tuning experiment."""
    dataset = pd.read_csv(DATASET_PATH)

    results = run_tuning(dataset)
    best = select_best_per_model(results)

    columns = [
        "model",
        "candidate",
        "parameters",
        "average_precision",
        "roc_auc",
        "f1",
    ]

    print("\n=== BUYERPULSE CONTROLLED MODEL TUNING ===")
    print("Evaluation partition: validation")
    print("Primary metric: average_precision")
    print("Candidates evaluated:", len(results))

    print("\n=== ALL CANDIDATES ===")
    print(
        results[columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    print("\n=== BEST CANDIDATE PER MODEL ===")
    print(
        best[columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    print("\nNo held-out test predictions were evaluated.")
    print("No customer-level predictions were exported.")


if __name__ == "__main__":
    main()
