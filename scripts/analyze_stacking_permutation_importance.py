"""Validation-only permutation importance for BuyerPulse Stacking.

Reconstructs the frozen Chronological Stacking architecture using
original training observations. Measures validation Average
Precision drops after independently permuting each input feature.

No tuning, feature selection, held-out test evaluation, or model
artifact modification.
"""

import csv
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.model import FEATURE_COLUMNS, TARGET_COLUMN
from src.stacking import (
    ChronologicalStackingClassifier,
    HORIZON_DAYS,
)
from src.train import _prepare_training_data


DATASET_PATH = Path("data/processed/buyerpulse_training.csv")
OUTPUT_PATH = Path(
    "reports/tables/stacking_permutation_importance.csv"
)

EXPECTED_TRAIN = 32873
EXPECTED_VALIDATION = 9538
EXPECTED_VALIDATION_AP = 0.6671309467024108

N_REPEATS = 5
RANDOM_SEED = 42

FIELDNAMES = [
    "rank",
    "feature",
    "baseline_average_precision",
    "mean_permuted_average_precision",
    "mean_ap_decrease",
    "std_ap_decrease",
    "min_ap_decrease",
    "max_ap_decrease",
    "repeats",
    "random_seed",
    "evaluation_partition",
]


def compute_permutation_importance(
    model,
    X_validation,
    y_validation,
    n_repeats=N_REPEATS,
    random_seed=RANDOM_SEED,
):
    """Measure feature-wise validation AP decreases.

    Higher mean_ap_decrease indicates greater sensitivity
    of the fitted model's ranking to that input feature.
    """

    if isinstance(n_repeats, bool) or not isinstance(
        n_repeats, int
    ) or n_repeats < 1:
        raise ValueError("n_repeats must be a positive integer")

    if isinstance(random_seed, bool) or not isinstance(
        random_seed, int
    ) or random_seed < 0:
        raise ValueError("random_seed must be nonnegative")

    X = pd.DataFrame(X_validation).copy()

    if list(X.columns) != list(FEATURE_COLUMNS):
        raise ValueError(
            "Validation features must match the frozen feature order"
        )

    y = np.asarray(y_validation, dtype=int)

    if len(X) != len(y) or len(X) < 2:
        raise ValueError(
            "Validation features and targets must align"
        )

    if not np.isin(y, [0, 1]).all() or len(np.unique(y)) != 2:
        raise ValueError(
            "Validation targets must contain both binary classes"
        )

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError(
            "Validation features must be finite"
        )

    positive_index = list(model.classes_).index(1)

    baseline_scores = model.predict_proba(
        X
    )[:, positive_index]

    baseline_ap = float(
        average_precision_score(y, baseline_scores)
    )

    rng = np.random.default_rng(random_seed)
    records = []

    for feature in FEATURE_COLUMNS:
        original = X[feature].to_numpy(copy=True)

        decreases = []
        permuted_scores = []

        for _ in range(n_repeats):
            modified = X.copy()
            modified[feature] = rng.permutation(original)

            probabilities = model.predict_proba(
                modified
            )[:, positive_index]

            permuted_ap = float(
                average_precision_score(y, probabilities)
            )

            permuted_scores.append(permuted_ap)
            decreases.append(baseline_ap - permuted_ap)

        records.append({
            "feature": feature,
            "baseline_average_precision": baseline_ap,
            "mean_permuted_average_precision": float(
                np.mean(permuted_scores)
            ),
            "mean_ap_decrease": float(np.mean(decreases)),
            "std_ap_decrease": float(
                np.std(decreases, ddof=1)
                if n_repeats > 1 else 0.0
            ),
            "min_ap_decrease": float(np.min(decreases)),
            "max_ap_decrease": float(np.max(decreases)),
            "repeats": n_repeats,
            "random_seed": random_seed,
            "evaluation_partition": "validation",
        })

    records.sort(
        key=lambda row: (
            -row["mean_ap_decrease"],
            row["feature"],
        )
    )

    for rank, record in enumerate(records, start=1):
        record["rank"] = rank

    return records


def main():
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(DATASET_PATH)

    columns = [
        "Customer ID",
        "ObservationDate",
        TARGET_COLUMN,
        "partition",
        *FEATURE_COLUMNS,
    ]

    # Load only development observations; never load
    # held-out labels into the model-analysis workflow.
    dataset = pd.read_csv(
        DATASET_PATH,
        usecols=columns,
    )

    dataset = dataset.loc[
        dataset["partition"].isin(["train", "validation"])
    ].copy()

    X_train, y_train, X_validation, y_validation = (
        _prepare_training_data(dataset)
    )

    if len(X_train) != EXPECTED_TRAIN:
        raise ValueError("Unexpected training sample count")

    if len(X_validation) != EXPECTED_VALIDATION:
        raise ValueError("Unexpected validation sample count")

    training_dates = pd.to_datetime(
        dataset.loc[
            dataset["partition"].eq("train"),
            "ObservationDate",
        ]
    )

    print("=== STACKING PERMUTATION IMPORTANCE ===", flush=True)
    print(f"Training samples: {len(X_train)}", flush=True)
    print(
        f"Validation samples: {len(X_validation)}",
        flush=True,
    )
    print(
        "Reconstructing frozen stacking model...",
        flush=True,
    )

    model = ChronologicalStackingClassifier(
        horizon_days=HORIZON_DAYS
    )

    model.fit(
        X_train,
        y_train,
        training_dates,
    )

    if len(model.fold_summary_) != 7:
        raise ValueError("Unexpected stacking fold count")

    if model.oof_samples_ != 25566:
        raise ValueError("Unexpected OOF sample count")

    positive_index = list(model.classes_).index(1)

    baseline_probabilities = model.predict_proba(
        X_validation
    )[:, positive_index]

    baseline_ap = float(
        average_precision_score(
            y_validation,
            baseline_probabilities,
        )
    )

    print(f"\nReproduced baseline AP: {baseline_ap:.10f}")

    if not np.isclose(
        baseline_ap,
        EXPECTED_VALIDATION_AP,
        atol=1e-8,
        rtol=0,
    ):
        raise ValueError(
            "Frozen validation AP could not be reproduced"
        )

    print(
        f"\nRunning {N_REPEATS} shuffles per feature...",
        flush=True,
    )

    records = compute_permutation_importance(
        model,
        X_validation,
        y_validation,
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=FIELDNAMES,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(records)

    print("\n=== FEATURE IMPORTANCE RANKING ===")

    for record in records:
        print(
            f"{record['rank']}. "
            f"{record['feature']:28s} "
            f"mean AP decrease="
            f"{record['mean_ap_decrease']:+.6f} "
            f"std={record['std_ap_decrease']:.6f}"
        )

    print(f"\nOutput: {OUTPUT_PATH}")
    print("Validation only. No held-out test evaluation.")
    print("Frozen model architecture and threshold unchanged.")


if __name__ == "__main__":
    main()
