"""Controlled validation-only comparison of 7 vs 10 BuyerPulse features.

Uses identical training and validation customer snapshots, targets,
model hyperparameters, and random seeds. Only the features change.

No test/embargo rows are loaded or scored.
No customer-level predictions are exported.
The frozen Stacking model is not modified.
"""

import csv
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluate import evaluate_binary_classifier
from src.experimental_features import EXPERIMENTAL_FEATURE_COLUMNS
from src.model import (
    RANDOM_STATE,
    build_logistic_regression_pipeline,
    build_random_forest_pipeline,
)
from src.training_dataset import (
    FEATURE_COLUMNS,
    KEY_COLUMNS,
    PARTITION_KEY,
    TARGET_KEY,
)


ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    ROOT / "data/processed/buyerpulse_experimental_10_features.csv"
)

OUTPUT_PATH = (
    ROOT / "reports/tables/experimental_feature_comparison.csv"
)

EXPECTED_DATASET_SHA256 = (
    "4d029b0f55da47e58fad5ce6b7274b3"
    "f688a571ecd0aa3c6dbb34a6f27d46d81"
)

ORIGINAL_FEATURES = list(FEATURE_COLUMNS)

EXPANDED_FEATURES = (
    ORIGINAL_FEATURES + list(EXPERIMENTAL_FEATURE_COLUMNS)
)

MODEL_FACTORIES = {
    "Logistic Regression": build_logistic_regression_pipeline,
    "Random Forest": build_random_forest_pipeline,
}

METRIC_COLUMNS = [
    "average_precision",
    "roc_auc",
    "precision",
    "recall",
    "f1",
    "tn",
    "fp",
    "fn",
    "tp",
]

FIELDNAMES = [
    "model",
    "feature_set",
    "feature_count",
    "evaluation_partition",
    "training_snapshots",
    "validation_snapshots",
    "classification_threshold",
    "random_state",
    *METRIC_COLUMNS,
]


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def load_development_data():
    """Load only the isolated experimental development dataset."""
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(DATASET_PATH)

    if sha256(DATASET_PATH) != EXPECTED_DATASET_SHA256:
        raise ValueError("Experimental dataset SHA-256 mismatch")

    data = pd.read_csv(
        DATASET_PATH,
        parse_dates=["ObservationDate"],
    )

    required = set(
        KEY_COLUMNS
        + EXPANDED_FEATURES
        + [TARGET_KEY, PARTITION_KEY]
    )

    if not required.issubset(data.columns):
        raise ValueError("Missing experimental dataset columns")

    if len(data) != 42411:
        raise ValueError("Unexpected development snapshot count")

    if data.duplicated(KEY_COLUMNS).any():
        raise ValueError("Duplicate customer-snapshot keys")

    if set(data[PARTITION_KEY]) != {"train", "validation"}:
        raise ValueError("Forbidden partition in development data")

    train = data.loc[
        data[PARTITION_KEY].eq("train")
    ].copy()

    validation = data.loc[
        data[PARTITION_KEY].eq("validation")
    ].copy()

    if len(train) != 32873 or len(validation) != 9538:
        raise ValueError("Unexpected chronological partition counts")

    if train[TARGET_KEY].isna().any() or (
        validation[TARGET_KEY].isna().any()
    ):
        raise ValueError("Missing target labels")

    if not data[TARGET_KEY].isin([0, 1]).all():
        raise ValueError("Nonbinary targets")

    values = data[EXPANDED_FEATURES].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Nonfinite model features")

    if (values < 0).any():
        raise ValueError("Negative model features")

    if (
        train["ObservationDate"].max()
        + pd.Timedelta(days=60)
        > validation["ObservationDate"].min()
    ):
        raise ValueError(
            "Training labels are not mature before validation"
        )

    train = train.sort_values(KEY_COLUMNS).reset_index(drop=True)

    validation = validation.sort_values(
        KEY_COLUMNS
    ).reset_index(drop=True)

    return train, validation


def run_comparison(train, validation):
    """Fit four models under two matched feature conditions."""
    if len(train) == 0 or len(validation) == 0:
        raise ValueError("Empty comparison partitions")

    if not train[PARTITION_KEY].eq("train").all():
        raise ValueError("Invalid training partition")

    if not validation[PARTITION_KEY].eq("validation").all():
        raise ValueError("Invalid validation partition")

    if not train[TARGET_KEY].isin([0, 1]).all():
        raise ValueError("Invalid training labels")

    if not validation[TARGET_KEY].isin([0, 1]).all():
        raise ValueError("Invalid validation labels")

    y_train = train[TARGET_KEY].to_numpy(dtype=int)

    y_validation = validation[TARGET_KEY].to_numpy(dtype=int)

    if np.unique(y_train).size != 2:
        raise ValueError("Training data requires both classes")

    if np.unique(y_validation).size != 2:
        raise ValueError("Validation data requires both classes")

    results = []

    for model_name, factory in MODEL_FACTORIES.items():
        for set_name, features in (
            ("original_7", ORIGINAL_FEATURES),
            ("experimental_10", EXPANDED_FEATURES),
        ):
            print(
                f"Fitting {model_name} "
                f"with {len(features)} features..."
            )

            X_train = train.loc[:, features]

            X_validation = validation.loc[:, features]

            model = factory()

            # The full pipeline is fitted on training data only.
            # For Logistic Regression, StandardScaler therefore
            # learns scaling statistics only from training rows.
            model.fit(X_train, y_train)

            positive_index = list(model.classes_).index(1)

            probabilities = model.predict_proba(
                X_validation
            )[:, positive_index]

            metrics = evaluate_binary_classifier(
                y_true=y_validation,
                y_score=probabilities,
                threshold=0.50,
            )

            record = {
                "model": model_name,
                "feature_set": set_name,
                "feature_count": len(features),
                "evaluation_partition": "validation",
                "training_snapshots": len(train),
                "validation_snapshots": len(validation),
                "classification_threshold": 0.50,
                "random_state": RANDOM_STATE,
            }

            for metric in METRIC_COLUMNS:
                record[metric] = metrics[metric]

            results.append(record)

    return results


def validate_results(results):
    if len(results) != 4:
        raise ValueError("Expected four model comparisons")

    expected_pairs = {
        (model, feature_set)
        for model in MODEL_FACTORIES
        for feature_set in ("original_7", "experimental_10")
    }

    actual_pairs = {
        (row["model"], row["feature_set"])
        for row in results
    }

    if actual_pairs != expected_pairs:
        raise ValueError("Missing or duplicate comparison records")

    for row in results:
        if row["evaluation_partition"] != "validation":
            raise ValueError("Non-validation comparison detected")

        if row["training_snapshots"] != 32873:
            raise ValueError("Training count mismatch")

        if row["validation_snapshots"] != 9538:
            raise ValueError("Validation count mismatch")

        if sum(row[key] for key in ("tn", "fp", "fn", "tp")) != 9538:
            raise ValueError("Invalid confusion matrix")

        for metric in (
            "average_precision",
            "roc_auc",
            "precision",
            "recall",
            "f1",
        ):
            value = float(row[metric])

            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Invalid {metric}")


def save_results(results):
    """Save aggregate metrics only, never customer-level scores."""
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing results: {OUTPUT_PATH}"
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open(
        "x",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=FIELDNAMES,
            lineterminator="\n",
        )

        writer.writeheader()
        writer.writerows(results)


def main():
    print("=== BUYERPULSE EXPERIMENTAL FEATURE COMPARISON ===")

    train, validation = load_development_data()

    print(f"Training snapshots: {len(train)}")
    print(f"Validation snapshots: {len(validation)}")
    print("Original features: 7")
    print("Experimental features: 10")
    print("Primary metric: Average Precision")
    print("Threshold: 0.50 (fixed)")

    results = run_comparison(train, validation)

    validate_results(results)

    print("\n=== VALIDATION RESULTS ===")

    summary = pd.DataFrame(results)

    print(
        summary[
            [
                "model",
                "feature_set",
                "average_precision",
                "roc_auc",
                "precision",
                "recall",
                "f1",
                "fn",
                "fp",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    print("\n=== CHANGE IN AVERAGE PRECISION ===")

    for model_name in MODEL_FACTORIES:
        rows = summary.loc[summary["model"].eq(model_name)]

        baseline = float(
            rows.loc[
                rows["feature_set"].eq("original_7"),
                "average_precision",
            ].iloc[0]
        )

        expanded = float(
            rows.loc[
                rows["feature_set"].eq("experimental_10"),
                "average_precision",
            ].iloc[0]
        )

        print(
            f"{model_name}: "
            f"7 features={baseline:.6f}, "
            f"10 features={expanded:.6f}, "
            f"delta={expanded - baseline:+.6f}"
        )

    save_results(results)

    print(f"\nSaved aggregate table: {OUTPUT_PATH}")
    print("No customer-level predictions exported.")
    print("No held-out test/embargo observations evaluated.")
    print("No frozen Stacking model or threshold modified.")
    print("Results are exploratory validation comparisons.")


if __name__ == "__main__":
    main()
