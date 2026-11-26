
"""Frozen held-out evaluation for BuyerPulse Phase 9.

Selected model: Chronological Stacking.
Model-selection freeze commit: 591e135.

This module defines the final evaluation function but does
not automatically execute it.

Only the original chronological training partition is used
for fitting. The held-out test partition is used exclusively
for the single planned final evaluation.

No model tuning, threshold selection, or test predictions
are exported.
"""

import numpy as np
import pandas as pd

from src.evaluate import evaluate_binary_classifier
from src.model import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
)
from src.stacking import (
    ChronologicalStackingClassifier,
    HORIZON_DAYS,
)
from src.target_labeling import assign_temporal_partition
from src.train import _validate_partition


FROZEN_COMMIT = "591e135"
FROZEN_MODEL = "chronological_stacking"
FROZEN_THRESHOLD = 0.50

ALLOWED_PARTITIONS = {
    "train",
    "validation",
    "embargo",
    "test",
}

EXPECTED_TEST_MONTHS = (
    "2011-08",
    "2011-09",
    "2011-10",
)

KEY_COLUMNS = (
    "Customer ID",
    "ObservationDate",
)


def prepare_frozen_evaluation(dataset):
    """Validate the dataset and extract train/test snapshots.

    No fitting or predictions occur in this function.
    """

    required = {
        *KEY_COLUMNS,
        *FEATURE_COLUMNS,
        TARGET_COLUMN,
        "partition",
    }

    missing = required - set(dataset.columns)

    if missing:
        raise ValueError(
            f"Missing dataset columns: {sorted(missing)}"
        )

    if dataset.empty:
        raise ValueError("Dataset cannot be empty.")

    if dataset["partition"].isna().any():
        raise ValueError(
            "Partition values cannot be missing."
        )

    if not dataset["partition"].isin(
        ALLOWED_PARTITIONS
    ).all():
        raise ValueError(
            "Unknown chronological partition."
        )

    if dataset[list(KEY_COLUMNS)].isna().any().any():
        raise ValueError(
            "Customer IDs and observation dates "
            "cannot be missing."
        )

    if dataset.duplicated(list(KEY_COLUMNS)).any():
        raise ValueError(
            "Duplicate customer-snapshot keys."
        )

    working = dataset.copy()

    working["ObservationDate"] = pd.to_datetime(
        working["ObservationDate"],
        errors="raise",
    )

    if working["ObservationDate"].isna().any():
        raise ValueError(
            "Observation dates cannot be missing."
        )

    # Audit partition labels against the project's
    # existing chronological partition assignment.
    for date, group in working.groupby("ObservationDate"):
        expected = assign_temporal_partition(date)

        if not group["partition"].eq(expected).all():
            raise ValueError(
                f"Partition mismatch at {date}."
            )

    train = working.loc[
        working["partition"].eq("train")
    ].copy()

    test = working.loc[
        working["partition"].eq("test")
    ].copy()

    # Reuse the existing training-partition validator.
    _validate_partition(train, "train")
    _validate_partition(test, "test")

    train_dates = train["ObservationDate"]
    test_dates = test["ObservationDate"]

    if (
        train_dates.max()
        + pd.Timedelta(days=HORIZON_DAYS)
        > test_dates.min()
    ):
        raise ValueError(
            "Training labels have not matured "
            "before held-out evaluation."
        )

    observed_test_months = tuple(
        sorted(
            test_dates.dt.strftime("%Y-%m").unique()
        )
    )

    if observed_test_months != EXPECTED_TEST_MONTHS:
        raise ValueError(
            "Unexpected held-out test months: "
            f"{observed_test_months}"
        )

    if not np.isfinite(
        test[list(FEATURE_COLUMNS)].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Test features must contain finite values."
        )

    return train, test


def evaluate_frozen_held_out(dataset):
    """Fit the frozen model and report aggregate test metrics.

    This function performs the held-out evaluation.

    Invoke it only after all synthetic tests have passed
    and the pre-test evaluation protocol is committed.
    """

    train, test = prepare_frozen_evaluation(dataset)

    X_train = train.loc[
        :,
        list(FEATURE_COLUMNS),
    ]

    y_train = train[
        TARGET_COLUMN
    ].astype(int)

    training_dates = train["ObservationDate"]

    # Frozen architecture and existing model factories.
    model = ChronologicalStackingClassifier(
        horizon_days=HORIZON_DAYS
    )

    model.fit(
        X_train,
        y_train,
        training_dates,
    )

    X_test = test.loc[
        :,
        list(FEATURE_COLUMNS),
    ]

    y_test = test[
        TARGET_COLUMN
    ].astype(int)

    positive_index = list(
        model.classes_
    ).index(1)

    test_scores = model.predict_proba(
        X_test
    )[:, positive_index]

    metrics = evaluate_binary_classifier(
        y_true=y_test,
        y_score=test_scores,
        threshold=FROZEN_THRESHOLD,
    )

    # Only aggregated results leave this function.
    return {
        "model": FROZEN_MODEL,
        "freeze_commit": FROZEN_COMMIT,
        "evaluation_partition": "test",
        "training_samples": int(len(train)),
        "test_samples": int(len(test)),
        "test_unique_customers": int(
            test["Customer ID"].nunique()
        ),
        "test_months": list(EXPECTED_TEST_MONTHS),
        "features": list(FEATURE_COLUMNS),
        "prediction_horizon_days": HORIZON_DAYS,
        **metrics,
    }
