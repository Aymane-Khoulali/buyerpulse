"""Validation-only ablation of BuyerPulse's experimental features.

Compare each engineered feature separately with the frozen
seven-feature input schema, plus the complete ten-feature set.

Only Logistic Regression and Random Forest are compared.
The previously selected Chronological Stacking model is untouched.

No held-out test predictions or customer-level outputs.
"""

import csv
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.compare_experimental_features import (
    EXPANDED_FEATURES,
    METRIC_COLUMNS,
    MODEL_FACTORIES,
    ORIGINAL_FEATURES,
    load_development_data,
)
from src.evaluate import evaluate_binary_classifier
from src.experimental_features import EXPERIMENTAL_FEATURE_COLUMNS
from src.model import RANDOM_STATE
from src.training_dataset import TARGET_KEY


OUTPUT_PATH = Path(
    "reports/tables/experimental_feature_ablation.csv"
)

COMPARISON_PATH = Path(
    "reports/tables/experimental_feature_comparison.csv"
)

FEATURE_SETS = {
    "original_7": ORIGINAL_FEATURES,
    "plus_interval_variability": (
        ORIGINAL_FEATURES + ["std_days_between_orders"]
    ),
    "plus_recent_spending": (
        ORIGINAL_FEATURES + ["monetary_90d"]
    ),
    "plus_customer_tenure": (
        ORIGINAL_FEATURES + ["customer_tenure_days"]
    ),
    "experimental_10": EXPANDED_FEATURES,
}

FIELDNAMES = [
    "model",
    "feature_set",
    "feature_count",
    "added_features",
    "evaluation_partition",
    "training_snapshots",
    "validation_snapshots",
    "classification_threshold",
    "random_state",
    *METRIC_COLUMNS,
    "ap_delta_vs_original_7",
]


def validate_feature_sets():
    """Check that ablations add only authorized historical features."""
    assert len(ORIGINAL_FEATURES) == 7
    assert len(EXPERIMENTAL_FEATURE_COLUMNS) == 3
    assert len(EXPANDED_FEATURES) == 10

    assert len(FEATURE_SETS) == 5

    for name, features in FEATURE_SETS.items():
        if features[:7] != ORIGINAL_FEATURES:
            raise ValueError(
                f"{name}: original feature order changed"
            )

        if len(features) != len(set(features)):
            raise ValueError(
                f"{name}: duplicate feature names"
            )

        added = features[7:]

        if not set(added).issubset(
            EXPERIMENTAL_FEATURE_COLUMNS
        ):
            raise ValueError(
                f"{name}: unauthorized added features"
            )

    if FEATURE_SETS["experimental_10"] != EXPANDED_FEATURES:
        raise ValueError("Expanded feature configuration mismatch")


def run_ablation(train, validation):
    """Fit equivalent model configurations across feature sets."""
    if len(train) != 32873 or len(validation) != 9538:
        raise ValueError("Unexpected development partition sizes")

    if not train["partition"].eq("train").all():
        raise ValueError("Training partition mismatch")

    if not validation["partition"].eq("validation").all():
        raise ValueError("Validation partition mismatch")

    y_train = train[TARGET_KEY].to_numpy(dtype=int)
    y_val = validation[TARGET_KEY].to_numpy(dtype=int)

    results = []

    for model_name, factory in MODEL_FACTORIES.items():
        for feature_set, columns in FEATURE_SETS.items():
            print(
                f"Fitting {model_name}: "
                f"{feature_set} ({len(columns)} features)..."
            )

            model = factory()

            model.fit(
                train.loc[:, columns],
                y_train,
            )

            positive_index = list(model.classes_).index(1)

            scores = model.predict_proba(
                validation.loc[:, columns]
            )[:, positive_index]

            metrics = evaluate_binary_classifier(
                y_true=y_val,
                y_score=scores,
                threshold=0.50,
            )

            record = {
                "model": model_name,
                "feature_set": feature_set,
                "feature_count": len(columns),
                "added_features": ";".join(columns[7:]),
                "evaluation_partition": "validation",
                "training_snapshots": len(train),
                "validation_snapshots": len(validation),
                "classification_threshold": 0.50,
                "random_state": RANDOM_STATE,
            }

            for metric in METRIC_COLUMNS:
                record[metric] = metrics[metric]

            results.append(record)

    for model_name in MODEL_FACTORIES:
        baseline = next(
            row
            for row in results
            if row["model"] == model_name
            and row["feature_set"] == "original_7"
        )

        for row in results:
            if row["model"] == model_name:
                row["ap_delta_vs_original_7"] = (
                    row["average_precision"]
                    - baseline["average_precision"]
                )

    return results


def verify_existing_comparison(results):
    """Reproduce the previous matched 7/10-feature experiment."""
    if not COMPARISON_PATH.is_file():
        raise FileNotFoundError(COMPARISON_PATH)

    with COMPARISON_PATH.open(
        newline="",
        encoding="utf-8",
    ) as handle:
        previous = list(csv.DictReader(handle))

    if len(previous) != 4:
        raise ValueError("Expected four original comparison rows")

    previous_pairs = [
        (row["model"], row["feature_set"])
        for row in previous
    ]

    if len(set(previous_pairs)) != 4:
        raise ValueError("Duplicate previous comparison records")

    for earlier in previous:
        model_name = earlier["model"]
        feature_set = earlier["feature_set"]

        matches = [
            row for row in results
            if row["model"] == model_name
            and row["feature_set"] == feature_set
        ]

        if len(matches) != 1:
            raise ValueError(
                "Original comparison configuration not reproduced"
            )

        current = matches[0]

        for metric in METRIC_COLUMNS:
            observed = float(current[metric])
            expected = float(earlier[metric])

            if not np.isclose(
                observed,
                expected,
                rtol=0,
                atol=1e-10,
            ):
                raise ValueError(
                    f"Reproduction mismatch: "
                    f"{model_name} {feature_set} {metric}"
                )


def validate_results(results):
    expected = {
        (model, feature_set)
        for model in MODEL_FACTORIES
        for feature_set in FEATURE_SETS
    }

    observed = [
        (row["model"], row["feature_set"])
        for row in results
    ]

    if len(observed) != len(expected):
        raise ValueError("Incorrect ablation result count")

    if len(set(observed)) != len(observed):
        raise ValueError("Duplicate ablation results")

    if set(observed) != expected:
        raise ValueError("Missing ablation configuration")

    for row in results:
        if row["evaluation_partition"] != "validation":
            raise ValueError("Forbidden evaluation partition")

        if row["training_snapshots"] != 32873:
            raise ValueError("Training count mismatch")

        if row["validation_snapshots"] != 9538:
            raise ValueError("Validation count mismatch")

        if row["classification_threshold"] != 0.50:
            raise ValueError("Threshold changed")

        if row["random_state"] != RANDOM_STATE:
            raise ValueError("Random state changed")

        if (
            sum(row[key] for key in ("tn", "fp", "fn", "tp"))
            != 9538
        ):
            raise ValueError("Confusion matrix mismatch")

        if not np.isfinite(
            row["ap_delta_vs_original_7"]
        ):
            raise ValueError("Invalid AP difference")

        for key in (
            "average_precision",
            "roc_auc",
            "precision",
            "recall",
            "f1",
        ):
            value = float(row[key])

            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Invalid metric: {key}")


def save_results(results):
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"Refusing to overwrite: {OUTPUT_PATH}"
        )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "x",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=FIELDNAMES,
            lineterminator="\n",
        )

        writer.writeheader()
        writer.writerows(results)


def main():
    print("=== BUYERPULSE FEATURE ABLATION ===")

    validate_feature_sets()

    train, validation = load_development_data()

    print(f"Training snapshots: {len(train)}")
    print(f"Validation snapshots: {len(validation)}")
    print("Primary metric: Average Precision")
    print("Five feature sets per algorithm")
    print("Classification threshold: 0.50 (fixed)")

    results = run_ablation(train, validation)

    validate_results(results)
    verify_existing_comparison(results)

    summary = pd.DataFrame(results)

    print("\n=== VALIDATION ABLATION RESULTS ===")

    print(
        summary[
            [
                "model",
                "feature_set",
                "average_precision",
                "ap_delta_vs_original_7",
                "roc_auc",
                "precision",
                "recall",
                "fn",
                "fp",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    save_results(results)

    print(f"\nSaved: {OUTPUT_PATH}")

    print("PASS: All four previous comparisons reproduced.")
    print("PASS: Only validation results exported.")
    print("PASS: Frozen seven-feature Stacking unchanged.")
    print("No held-out test evaluation.")
    print("These are exploratory feature-ablation results.")


if __name__ == "__main__":
    main()
