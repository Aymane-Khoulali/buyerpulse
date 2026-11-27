"""Random-noise negative control for BuyerPulse Random Forest.

Compares the original seven-feature Random Forest with
experimental eight-feature versions containing independent
random noise.

Development partitions only. Does not modify the frozen
Stacking architecture or perform held-out test evaluation.
"""

import csv
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.model import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    build_random_forest_pipeline,
)
from src.train import _prepare_training_data


DATASET_PATH = Path("data/processed/buyerpulse_training.csv")
OUTPUT_PATH = Path(
    "reports/tables/random_noise_control.csv"
)

NOISE_COLUMN = "random_noise_control"
NOISE_SEEDS = (101, 202, 303, 404, 505)
PERMUTATION_REPEATS = 5
EXPECTED_TRAIN = 32873
EXPECTED_VALIDATION = 9538
EXPECTED_RF_VALIDATION_AP = 0.6642219708

FIELDNAMES = [
    "noise_seed",
    "baseline_ap",
    "augmented_ap",
    "augmented_minus_baseline_ap",
    "noise_permutation_mean_ap_decrease",
    "noise_permutation_sd_ap_decrease",
    "validation_samples",
    "noise_permutation_repeats",
    "evaluation_partition",
]


def create_noise_features(
    X_train,
    X_validation,
    seed,
):
    """Create independently sampled synthetic noise columns."""

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("Noise seed must be an integer")

    train = X_train.copy(deep=True)
    validation = X_validation.copy(deep=True)

    if NOISE_COLUMN in train or NOISE_COLUMN in validation:
        raise ValueError("Noise column already exists")

    rng = np.random.default_rng(seed)

    train[NOISE_COLUMN] = rng.standard_normal(len(train))
    validation[NOISE_COLUMN] = rng.standard_normal(
        len(validation)
    )

    return train, validation


def evaluate_noise_importance(
    model,
    X_validation,
    y_validation,
    seed,
    repeats=PERMUTATION_REPEATS,
):
    """Measure validation AP sensitivity to the noise column."""

    if isinstance(repeats, bool) or not isinstance(
        repeats, int
    ) or repeats < 1:
        raise ValueError("Repeats must be a positive integer")

    if NOISE_COLUMN not in X_validation.columns:
        raise ValueError("Missing random-noise column")

    y = np.asarray(y_validation, dtype=int)

    if len(X_validation) != len(y):
        raise ValueError("Validation sizes do not align")

    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Validation requires both target classes")

    positive_index = list(model.classes_).index(1)
    baseline_scores = model.predict_proba(
        X_validation
    )[:, positive_index]

    baseline_ap = float(
        average_precision_score(y, baseline_scores)
    )

    rng = np.random.default_rng(seed)
    original_noise = X_validation[
        NOISE_COLUMN
    ].to_numpy(copy=True)

    decreases = []

    for _ in range(repeats):
        shuffled = X_validation.copy(deep=True)
        shuffled[NOISE_COLUMN] = rng.permutation(
            original_noise
        )

        scores = model.predict_proba(
            shuffled
        )[:, positive_index]

        ap = float(average_precision_score(y, scores))
        decreases.append(baseline_ap - ap)

    return {
        "mean_ap_decrease": float(np.mean(decreases)),
        "sd_ap_decrease": float(
            np.std(decreases, ddof=1)
            if repeats > 1 else 0.0
        ),
    }


def run_noise_experiment(
    X_train,
    y_train,
    X_validation,
    y_validation,
    seeds=NOISE_SEEDS,
):
    """Fit isolated Random Forest controls on training only."""

    if not seeds:
        raise ValueError("At least one noise seed is required")

    if len(set(seeds)) != len(seeds):
        raise ValueError("Noise seeds must be unique")

    for frame in (X_train, X_validation):
        if list(frame.columns) != list(FEATURE_COLUMNS):
            raise ValueError(
                "Unexpected original feature configuration"
            )

        if not np.isfinite(
            frame.to_numpy(dtype=float)
        ).all():
            raise ValueError("Features must be finite")

    if len(X_train) != len(y_train):
        raise ValueError("Training sizes do not align")

    if len(X_validation) != len(y_validation):
        raise ValueError("Validation sizes do not align")

    baseline_model = build_random_forest_pipeline()
    baseline_model.fit(X_train, y_train)

    positive_index = list(baseline_model.classes_).index(1)

    baseline_ap = float(
        average_precision_score(
            y_validation,
            baseline_model.predict_proba(
                X_validation
            )[:, positive_index],
        )
    )

    records = []

    for seed in seeds:
        augmented_train, augmented_validation = (
            create_noise_features(
                X_train,
                X_validation,
                seed,
            )
        )

        experiment_model = build_random_forest_pipeline()
        experiment_model.fit(
            augmented_train,
            y_train,
        )

        positive_index = list(
            experiment_model.classes_
        ).index(1)

        augmented_ap = float(
            average_precision_score(
                y_validation,
                experiment_model.predict_proba(
                    augmented_validation
                )[:, positive_index],
            )
        )

        importance = evaluate_noise_importance(
            experiment_model,
            augmented_validation,
            y_validation,
            seed=seed + 10000,
        )

        records.append({
            "noise_seed": seed,
            "baseline_ap": baseline_ap,
            "augmented_ap": augmented_ap,
            "augmented_minus_baseline_ap": (
                augmented_ap - baseline_ap
            ),
            "noise_permutation_mean_ap_decrease": (
                importance["mean_ap_decrease"]
            ),
            "noise_permutation_sd_ap_decrease": (
                importance["sd_ap_decrease"]
            ),
            "validation_samples": len(X_validation),
            "noise_permutation_repeats": (
                PERMUTATION_REPEATS
            ),
            "evaluation_partition": "validation",
        })

    return records


def main():
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(DATASET_PATH)

    columns = [
        "Customer ID",
        "ObservationDate",
        "partition",
        TARGET_COLUMN,
        *FEATURE_COLUMNS,
    ]

    dataset = pd.read_csv(
        DATASET_PATH,
        usecols=columns,
    )

    development = dataset.loc[
        dataset["partition"].isin(["train", "validation"])
    ].copy()

    (
        X_train,
        y_train,
        X_validation,
        y_validation,
    ) = _prepare_training_data(development)

    if len(X_train) != EXPECTED_TRAIN:
        raise ValueError("Unexpected training sample count")

    if len(X_validation) != EXPECTED_VALIDATION:
        raise ValueError("Unexpected validation sample count")

    print("=== RANDOM NOISE NEGATIVE CONTROL ===", flush=True)
    print(
        f"Training: {len(X_train)} | "
        f"Validation: {len(X_validation)}",
        flush=True,
    )
    print(
        "Model: Random Forest, unchanged hyperparameters",
        flush=True,
    )
    print(
        f"Independent noise seeds: {len(NOISE_SEEDS)}",
        flush=True,
    )

    records = run_noise_experiment(
        X_train,
        y_train,
        X_validation,
        y_validation,
    )

    baseline_ap = records[0]["baseline_ap"]

    if not np.isclose(
        baseline_ap,
        EXPECTED_RF_VALIDATION_AP,
        atol=1e-8,
        rtol=0,
    ):
        raise ValueError(
            f"Random Forest baseline mismatch: {baseline_ap}"
        )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=FIELDNAMES,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(records)

    print(f"\nBaseline RF AP: {baseline_ap:.10f}")
    print("\n=== NOISE SEED RESULTS ===")

    for row in records:
        print(
            f"Seed {row['noise_seed']}: "
            f"augmented AP={row['augmented_ap']:.6f} | "
            f"AP change="
            f"{row['augmented_minus_baseline_ap']:+.6f} | "
            f"noise importance="
            f"{row['noise_permutation_mean_ap_decrease']:+.6f}"
        )

    changes = np.array([
        row["augmented_minus_baseline_ap"]
        for row in records
    ])

    noise_importances = np.array([
        row["noise_permutation_mean_ap_decrease"]
        for row in records
    ])

    print("\n=== EXPERIMENT SUMMARY ===")
    print(f"Mean augmented AP change: {changes.mean():+.6f}")
    print(f"SD of AP changes: {changes.std(ddof=1):.6f}")
    print(
        f"Mean noise permutation importance: "
        f"{noise_importances.mean():+.6f}"
    )
    print(f"Output: {OUTPUT_PATH}")
    print("Random Forest diagnostic only.")
    print("No frozen Stacking modification.")
    print("No held-out test evaluation.")


if __name__ == "__main__":
    main()
