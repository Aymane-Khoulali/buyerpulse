
"""Chronological model training workflow for BuyerPulse.

Fit only on the training partition and evaluate on validation.
Embargo and held-out test observations are excluded from
model fitting and model selection.
"""

import numpy as np
import pandas as pd

from src.evaluate import evaluate_binary_classifier
from src.model import (
    FEATURE_COLUMNS,
    PARTITION_COLUMN,
    TARGET_COLUMN,
    build_decision_tree_pipeline,
    build_knn_pipeline,
    build_logistic_regression_pipeline,
    build_random_forest_pipeline,
)


def _validate_partition(frame, name):
    """Validate a single modeling partition."""
    if frame.empty:
        raise ValueError(
            f"{name} partition cannot be empty."
        )

    if frame[
        ["Customer ID", "ObservationDate"]
    ].isna().any().any():
        raise ValueError(
            f"{name} contains missing snapshot keys."
        )

    if frame.duplicated(
        ["Customer ID", "ObservationDate"]
    ).any():
        raise ValueError(
            f"{name} contains duplicate snapshot keys."
        )

    if frame[TARGET_COLUMN].isna().any():
        raise ValueError(
            f"{name} contains missing targets."
        )

    if not frame[TARGET_COLUMN].isin([0, 1]).all():
        raise ValueError(
            f"{name} must contain binary targets."
        )

    features = frame.loc[:, list(FEATURE_COLUMNS)]

    for column in FEATURE_COLUMNS:
        if not pd.api.types.is_numeric_dtype(
            features[column]
        ):
            raise ValueError(
                f"{name}: {column} must be numeric."
            )

    if not np.isfinite(
        features.to_numpy(dtype=float)
    ).all():
        raise ValueError(
            f"{name} contains non-finite features."
        )

    if frame[TARGET_COLUMN].nunique() != 2:
        raise ValueError(
            f"{name} must contain both target classes."
        )


def _prepare_training_data(dataset):
    """Extract and validate chronological training/validation data."""
    required = {
        "Customer ID",
        "ObservationDate",
        TARGET_COLUMN,
        PARTITION_COLUMN,
        *FEATURE_COLUMNS,
    }

    missing = required - set(dataset.columns)

    if missing:
        raise ValueError(
            f"Missing dataset columns: {sorted(missing)}"
        )

    train = dataset.loc[
        dataset[PARTITION_COLUMN].eq("train")
    ].copy()

    validation = dataset.loc[
        dataset[PARTITION_COLUMN].eq("validation")
    ].copy()

    _validate_partition(train, "train")
    _validate_partition(validation, "validation")

    train_dates = pd.to_datetime(
        train["ObservationDate"],
        errors="raise",
    )

    validation_dates = pd.to_datetime(
        validation["ObservationDate"],
        errors="raise",
    )

    if train_dates.max() >= validation_dates.min():
        raise ValueError(
            "Train and validation observation dates overlap."
        )

    X_train = train.loc[:, list(FEATURE_COLUMNS)]
    y_train = train[TARGET_COLUMN].astype(int)

    X_validation = validation.loc[
        :, list(FEATURE_COLUMNS)
    ]
    y_validation = validation[TARGET_COLUMN].astype(int)

    return (
        X_train,
        y_train,
        X_validation,
        y_validation,
    )


def _train_and_evaluate(dataset, model):
    """Fit a supplied pipeline and evaluate on validation only."""
    (
        X_train,
        y_train,
        X_validation,
        y_validation,
    ) = _prepare_training_data(dataset)

    # Fit exclusively on chronological training observations.
    model.fit(X_train, y_train)

    positive_class_index = list(
        model.classes_
    ).index(1)

    validation_scores = model.predict_proba(
        X_validation
    )[:, positive_class_index]

    metrics = evaluate_binary_classifier(
        y_true=y_validation,
        y_score=validation_scores,
        threshold=0.5,
    )

    return model, metrics


def train_logistic_regression(dataset):
    """Train Logistic Regression; evaluate on validation only."""
    model = build_logistic_regression_pipeline()
    return _train_and_evaluate(dataset, model)


def train_knn(dataset, n_neighbors=5):
    """Train KNN; evaluate on validation only."""
    model = build_knn_pipeline(
        n_neighbors=n_neighbors
    )
    return _train_and_evaluate(dataset, model)


def train_decision_tree(
    dataset,
    max_depth=5,
    min_samples_leaf=20,
):
    """Train Decision Tree; evaluate on validation only."""
    model = build_decision_tree_pipeline(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
    )

    return _train_and_evaluate(dataset, model)


def train_random_forest(
    dataset,
    n_estimators=200,
    max_depth=8,
    min_samples_leaf=20,
):
    """Train bootstrap Random Forest; evaluate on validation only.

    Returns the fitted pipeline and aggregate metrics.
    No held-out test observations are used.
    """
    model = build_random_forest_pipeline(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
    )

    return _train_and_evaluate(dataset, model)


def _print_metrics(name, metrics):
    """Display aggregate validation metrics."""
    print(f"\n=== BUYERPULSE {name} ===")
    print("Evaluation partition: validation")
    print("Features:", len(FEATURE_COLUMNS))
    print("\n=== VALIDATION METRICS ===")

    for metric_name, value in metrics.items():
        if isinstance(value, float):
            print(f"{metric_name}: {value:.6f}")
        else:
            print(f"{metric_name}: {value}")


if __name__ == "__main__":
    dataset = pd.read_csv(
        "data/processed/buyerpulse_training.csv"
    )

    _, metrics = train_logistic_regression(dataset)
    _print_metrics("LOGISTIC REGRESSION", metrics)
