"""Validation-only false-negative diagnostics for frozen Stacking.

Reconstructs the original seven-feature Chronological Stacking model
using the original training partition. Analyzes validation predictions,
feature profiles, and exploratory classification thresholds.

No held-out test predictions, retraining choices, threshold changes,
or individual customer records are exported.
"""

import csv
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from src.model import FEATURE_COLUMNS, TARGET_COLUMN
from src.stacking import (
    ChronologicalStackingClassifier,
    HORIZON_DAYS,
)
from src.train import _prepare_training_data


DATASET_PATH = Path("data/processed/buyerpulse_training.csv")
OUTPUT_DIR = Path("reports/tables")

FROZEN_THRESHOLD = 0.50
EXPECTED_AP = 0.6671309467024108
EXPECTED_TRAIN = 32873
EXPECTED_VALIDATION = 9538

SCORE_EDGES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5,
               0.6, 0.7, 0.8, 0.9, 1.0)

EXPLORATORY_THRESHOLDS = (
    0.20, 0.25, 0.30, 0.35, 0.40,
    0.45, 0.50, 0.55, 0.60, 0.65, 0.70,
)


def validate_predictions(X, y, scores):
    """Validate aligned, finite validation predictions."""
    frame = pd.DataFrame(X).copy()
    labels = np.asarray(y)
    probabilities = np.asarray(scores, dtype=float)

    if list(frame.columns) != list(FEATURE_COLUMNS):
        raise ValueError("Unexpected feature columns or order")

    if not (
        len(frame) == len(labels) == len(probabilities)
    ):
        raise ValueError("Features, labels, and scores must align")

    if len(frame) == 0:
        raise ValueError("Validation partition cannot be empty")

    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Targets must be binary")

    if len(np.unique(labels)) != 2:
        raise ValueError("Both target classes are required")

    if not np.isfinite(
        frame.to_numpy(dtype=float)
    ).all():
        raise ValueError("Feature values must be finite")

    if not np.isfinite(probabilities).all():
        raise ValueError("Prediction scores must be finite")

    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Prediction scores must be probabilities")

    return (
        frame.reset_index(drop=True),
        labels.astype(int),
        probabilities,
    )


def analyze_score_bands(y, scores):
    """Aggregate actual positives/negatives by score interval."""
    labels = np.asarray(y, dtype=int)
    probabilities = np.asarray(scores, dtype=float)

    if len(labels) != len(probabilities):
        raise ValueError("Labels and scores must align")

    records = []

    for index, (lower, upper) in enumerate(
        zip(SCORE_EDGES[:-1], SCORE_EDGES[1:])
    ):
        if index == len(SCORE_EDGES) - 2:
            mask = (
                (probabilities >= lower)
                & (probabilities <= upper)
            )
        else:
            mask = (
                (probabilities >= lower)
                & (probabilities < upper)
            )

        positives = int(np.sum(labels[mask] == 1))
        negatives = int(np.sum(labels[mask] == 0))
        count = positives + negatives

        records.append({
            "score_lower": lower,
            "score_upper": upper,
            "snapshots": count,
            "actual_positives": positives,
            "actual_negatives": negatives,
            "observed_positive_rate": (
                positives / count if count else 0.0
            ),
            "below_frozen_threshold": upper <= FROZEN_THRESHOLD,
            "evaluation_partition": "validation",
        })

    if sum(r["snapshots"] for r in records) != len(labels):
        raise ValueError("Score bands do not cover all observations")

    return records


def analyze_positive_profiles(X, y, scores):
    """Compare false-negative and true-positive feature profiles."""
    frame, labels, probabilities = validate_predictions(
        X, y, scores
    )

    positive_mask = labels == 1
    predicted_positive = probabilities >= FROZEN_THRESHOLD

    groups = {
        "false_negative": positive_mask & ~predicted_positive,
        "true_positive": positive_mask & predicted_positive,
    }

    records = []

    for name, mask in groups.items():
        group = frame.loc[mask]

        if group.empty:
            raise ValueError(
                f"Cannot profile empty group: {name}"
            )

        for feature in FEATURE_COLUMNS:
            values = group[feature].to_numpy(dtype=float)

            records.append({
                "group": name,
                "feature": feature,
                "snapshots": len(group),
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "standard_deviation": float(
                    np.std(values, ddof=1)
                    if len(values) > 1 else 0.0
                ),
                "q1": float(np.quantile(values, 0.25)),
                "q3": float(np.quantile(values, 0.75)),
                "evaluation_partition": "validation",
                "classification_threshold": FROZEN_THRESHOLD,
            })

    return records


def analyze_threshold_scenarios(
    y,
    scores,
    thresholds=EXPLORATORY_THRESHOLDS,
):
    """Calculate descriptive validation scenarios, not tuning."""
    labels = np.asarray(y, dtype=int)
    probabilities = np.asarray(scores, dtype=float)

    if len(labels) != len(probabilities):
        raise ValueError("Labels and scores must align")

    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Both target classes are required")

    if not thresholds:
        raise ValueError("At least one threshold is required")

    records = []

    for threshold in thresholds:
        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between zero and one")

        predicted = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            labels, predicted, labels=[0, 1]
        ).ravel()

        records.append({
            "threshold": float(threshold),
            "precision": float(
                precision_score(
                    labels, predicted, zero_division=0
                )
            ),
            "recall": float(
                recall_score(
                    labels, predicted, zero_division=0
                )
            ),
            "f1": float(
                f1_score(
                    labels, predicted, zero_division=0
                )
            ),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "evaluation_partition": "validation",
            "scenario_type": (
                "frozen" if threshold == FROZEN_THRESHOLD
                else "exploratory"
            ),
        })

    return records


def write_csv(path, records):
    """Write deterministic line-ending CSV output."""
    if not records:
        raise ValueError("Cannot write an empty results table")

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(records[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(records)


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

    dataset = pd.read_csv(
        DATASET_PATH,
        usecols=columns,
    )

    development = dataset.loc[
        dataset["partition"].isin(["train", "validation"])
    ].copy()

    X_train, y_train, X_validation, y_validation = (
        _prepare_training_data(development)
    )

    if len(X_train) != EXPECTED_TRAIN:
        raise ValueError("Unexpected training sample count")

    if len(X_validation) != EXPECTED_VALIDATION:
        raise ValueError("Unexpected validation sample count")

    dates = pd.to_datetime(
        development.loc[
            development["partition"].eq("train"),
            "ObservationDate",
        ]
    )

    print("=== STACKING FALSE-NEGATIVE DIAGNOSTICS ===",
          flush=True)
    print(
        f"Training: {len(X_train)} | "
        f"Validation: {len(X_validation)}",
        flush=True,
    )
    print("Reconstructing frozen Stacking model...", flush=True)

    model = ChronologicalStackingClassifier(
        horizon_days=HORIZON_DAYS
    )
    model.fit(X_train, y_train, dates)

    index = list(model.classes_).index(1)
    scores = model.predict_proba(
        X_validation
    )[:, index]

    X, labels, probabilities = validate_predictions(
        X_validation, y_validation, scores
    )

    baseline_ap = float(
        average_precision_score(labels, probabilities)
    )

    if not np.isclose(
        baseline_ap, EXPECTED_AP,
        atol=1e-8,
        rtol=0,
    ):
        raise ValueError(
            "Frozen validation AP reproduction failed"
        )

    score_bands = analyze_score_bands(
        labels, probabilities
    )
    profiles = analyze_positive_profiles(
        X, labels, probabilities
    )
    thresholds = analyze_threshold_scenarios(
        labels, probabilities
    )

    frozen = next(
        record for record in thresholds
        if record["threshold"] == FROZEN_THRESHOLD
    )

    expected_confusion = (
        frozen["tn"] == 6466
        and frozen["fp"] == 357
        and frozen["fn"] == 1686
        and frozen["tp"] == 1029
    )

    if not expected_confusion:
        raise ValueError(
            "Frozen validation confusion matrix mismatch"
        )

    write_csv(
        OUTPUT_DIR / "stacking_validation_score_distribution.csv",
        score_bands,
    )
    write_csv(
        OUTPUT_DIR / "stacking_false_negative_profiles.csv",
        profiles,
    )
    write_csv(
        OUTPUT_DIR / "stacking_validation_threshold_scenarios.csv",
        thresholds,
    )

    print(f"\nReproduced validation AP: {baseline_ap:.10f}")

    print("\n=== FROZEN CONFUSION MATRIX ===")
    print(
        f"TN={frozen['tn']} FP={frozen['fp']} "
        f"FN={frozen['fn']} TP={frozen['tp']}"
    )

    print("\n=== MISSED POSITIVES BY SCORE BAND ===")

    missed = 0
    for record in score_bands:
        if record["below_frozen_threshold"]:
            missed += record["actual_positives"]
            print(
                f"[{record['score_lower']:.1f}, "
                f"{record['score_upper']:.1f}): "
                f"{record['actual_positives']} missed positives"
            )

    if missed != frozen["fn"]:
        raise ValueError("False-negative band totals mismatch")

    print("\n=== FEATURE PROFILE COMPARISON ===")

    for feature in FEATURE_COLUMNS:
        fn = next(
            r for r in profiles
            if r["feature"] == feature
            and r["group"] == "false_negative"
        )
        tp = next(
            r for r in profiles
            if r["feature"] == feature
            and r["group"] == "true_positive"
        )

        print(
            f"{feature:28s} "
            f"FN median={fn['median']:10.3f} | "
            f"TP median={tp['median']:10.3f}"
        )

    print("\n=== EXPLORATORY THRESHOLD SCENARIOS ===")

    for row in thresholds:
        print(
            f"threshold={row['threshold']:.2f} "
            f"precision={row['precision']:.4f} "
            f"recall={row['recall']:.4f} "
            f"FN={row['fn']:4d} FP={row['fp']:4d}"
        )

    print("\nThree aggregate CSV tables generated.")
    print("No customer-level predictions exported.")
    print("Frozen decision threshold remains 0.50.")
    print("No held-out test evaluation.")


if __name__ == "__main__":
    main()
