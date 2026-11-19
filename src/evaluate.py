"""Model evaluation and aggregated error analysis for BuyerPulse.

This module evaluates supplied predictions. It does not train
models, select thresholds, or evaluate test data for model selection.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


TARGET = "repeat_purchase_60d"
CUSTOMER = "Customer ID"
SNAPSHOT = "ObservationDate"
PARTITION = "partition"

ERROR_FEATURES = (
    "recency_days",
    "frequency",
    "monetary",
)


def _validate_labels_and_scores(y_true, y_score):
    """Validate binary labels and positive-class probability scores."""
    labels = np.asarray(y_true)
    scores = np.asarray(y_score)

    if labels.ndim != 1 or scores.ndim != 1:
        raise ValueError("Labels and scores must be one-dimensional.")

    if len(labels) == 0 or len(labels) != len(scores):
        raise ValueError(
            "Labels and scores must have equal, nonzero lengths."
        )

    if pd.isna(labels).any() or not np.isin(labels, [0, 1]).all():
        raise ValueError("Target labels must contain only 0 and 1.")

    try:
        scores = scores.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Scores must be numeric.") from exc

    if not np.isfinite(scores).all():
        raise ValueError("Scores must contain only finite values.")

    if ((scores < 0) | (scores > 1)).any():
        raise ValueError("Probabilities must be between 0 and 1.")

    return labels.astype(int), scores


def _validate_threshold(threshold):
    """Validate a fixed, externally selected decision threshold."""
    if (
        isinstance(threshold, (bool, np.bool_))
        or not isinstance(threshold, (int, float, np.number))
        or not np.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise ValueError("Threshold must be between 0 and 1.")


def evaluate_binary_classifier(
    y_true,
    y_score,
    threshold=0.5,
):
    """Calculate ranking and fixed-threshold classification metrics.

    ROC-AUC is undefined when only one target class is present.
    In that case, it is reported as NaN.
    """
    labels, scores = _validate_labels_and_scores(
        y_true, y_score
    )
    _validate_threshold(threshold)

    predictions = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1],
    ).ravel()

    prevalence = float(labels.mean())

    # Explicit conventions for single-class evaluation.
    # Avoid undefined ranking metrics and sklearn warnings.
    if labels.sum() == 0:
        average_precision = 0.0
    elif labels.sum() == len(labels):
        average_precision = 1.0
    else:
        average_precision = float(
            average_precision_score(labels, scores)
        )

    return {
        "samples": int(len(labels)),
        "positives": int(labels.sum()),
        "negatives": int((labels == 0).sum()),
        "positive_prevalence": prevalence,
        "random_ap_reference": prevalence,
        "average_precision": average_precision,
        "roc_auc": (
            float(roc_auc_score(labels, scores))
            if len(np.unique(labels)) == 2
            else float("nan")
        ),
        "precision": float(
            precision_score(
                labels, predictions, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                labels, predictions, zero_division=0
            )
        ),
        "f1": float(
            f1_score(labels, predictions, zero_division=0)
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "threshold": float(threshold),
    }


def precision_recall_curve_data(y_true, y_score):
    """Return PR-curve coordinates without plotting or saving data."""
    labels, scores = _validate_labels_and_scores(
        y_true, y_score
    )

    if labels.sum() == 0 or labels.sum() == len(labels):
        # A discriminative PR curve is not meaningful when
        # the observed target contains only one class.
        return {
            "precision": np.array([], dtype=float),
            "recall": np.array([], dtype=float),
            "thresholds": np.array([], dtype=float),
            "average_precision": float(labels.mean()),
            "curve_defined": False,
        }

    precision, recall, thresholds = precision_recall_curve(
        labels, scores
    )

    return {
        "precision": precision,
        "recall": recall,
        "thresholds": thresholds,
        "average_precision": float(
            average_precision_score(labels, scores)
        ),
        "curve_defined": True,
    }


def class_balance_summary(dataset):
    """Summarize class prevalence across chronological partitions."""
    required = {TARGET, PARTITION}
    missing = required - set(dataset.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    allowed = {"train", "validation", "test", "embargo"}

    if dataset.empty:
        raise ValueError("Dataset cannot be empty.")

    if dataset[PARTITION].isna().any():
        raise ValueError("Partition values cannot be missing.")

    if not dataset[PARTITION].isin(allowed).all():
        raise ValueError("Unknown chronological partition.")

    if (
        dataset[TARGET].isna().any()
        or not dataset[TARGET].isin([0, 1]).all()
    ):
        raise ValueError("Target must contain only binary labels.")

    summary = (
        dataset.groupby(PARTITION)[TARGET]
        .agg(samples="size", positives="sum")
        .reset_index()
    )

    summary["negatives"] = (
        summary["samples"] - summary["positives"]
    )

    summary["positive_rate"] = (
        summary["positives"] / summary["samples"]
    )

    summary["random_ap_reference"] = (
        summary["positive_rate"]
    )

    return summary


def _validate_validation_frame(frame):
    """Enforce unique keys and validation-only model selection."""
    required = {CUSTOMER, SNAPSHOT, TARGET, PARTITION}
    missing = required - set(frame.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if frame.empty:
        raise ValueError("Validation data cannot be empty.")

    if frame[PARTITION].isna().any():
        raise ValueError("Partition cannot contain missing values.")

    if not frame[PARTITION].eq("validation").all():
        raise ValueError(
            "Model comparison requires validation-only rows. "
            "Test, train, and embargo rows are not allowed."
        )

    if frame[[CUSTOMER, SNAPSHOT]].isna().any().any():
        raise ValueError("Snapshot keys cannot be missing.")

    if frame.duplicated([CUSTOMER, SNAPSHOT]).any():
        raise ValueError("Duplicate customer-snapshot keys.")

    if (
        frame[TARGET].isna().any()
        or not frame[TARGET].isin([0, 1]).all()
    ):
        raise ValueError("Target must contain only 0 and 1.")


def compare_classifiers(
    validation_frame: pd.DataFrame,
    score_columns: Sequence[str],
    threshold=0.5,
) -> pd.DataFrame:
    """Compare classifiers on identical validation snapshots.

    Each model's score column must appear in the same validated
    DataFrame, ensuring identical keys, labels, and sample counts.

    Ranking is by average precision, then ROC-AUC.
    The decision threshold is fixed, not optimized here.
    """
    _validate_validation_frame(validation_frame)
    _validate_threshold(threshold)

    if not score_columns:
        raise ValueError("At least one score column is required.")

    if len(set(score_columns)) != len(score_columns):
        raise ValueError("Duplicate model score columns.")

    missing = set(score_columns) - set(validation_frame.columns)

    if missing:
        raise ValueError(
            f"Missing model score columns: {sorted(missing)}"
        )

    results = []

    for column in score_columns:
        metrics = evaluate_binary_classifier(
            validation_frame[TARGET],
            validation_frame[column],
            threshold=threshold,
        )

        results.append({"model": column, **metrics})

    return (
        pd.DataFrame(results)
        .sort_values(
            ["average_precision", "roc_auc"],
            ascending=False,
            na_position="last",
        )
        .reset_index(drop=True)
    )


def error_analysis_summary(
    validation_frame: pd.DataFrame,
    score_column: str,
    threshold=0.5,
    n_bins=4,
) -> pd.DataFrame:
    """Aggregate FP/FN patterns by historical customer features.

    No Customer IDs, timestamps, or individual predictions
    are returned.

    Bin boundaries are exploratory and are not saved as
    learned model parameters.
    """
    _validate_validation_frame(validation_frame)
    _validate_threshold(threshold)

    if not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer.")

    required = set(ERROR_FEATURES) | {score_column}
    missing = required - set(validation_frame.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    labels, scores = _validate_labels_and_scores(
        validation_frame[TARGET],
        validation_frame[score_column],
    )

    working = validation_frame[
        list(ERROR_FEATURES)
    ].copy()

    for feature in ERROR_FEATURES:
        try:
            working[feature] = pd.to_numeric(
                working[feature],
                errors="raise",
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{feature} must be numeric."
            ) from exc

        if not np.isfinite(
            working[feature].to_numpy(dtype=float)
        ).all():
            raise ValueError(
                f"{feature} must contain finite values."
            )

    predictions = (scores >= threshold).astype(int)

    working["actual"] = labels
    working["predicted"] = predictions

    working["is_fp"] = (
        (labels == 0) & (predictions == 1)
    ).astype(int)

    working["is_fn"] = (
        (labels == 1) & (predictions == 0)
    ).astype(int)

    summaries = []

    for feature in ERROR_FEATURES:
        values = working[feature]
        unique_count = values.nunique()

        if unique_count == 1:
            groups = pd.Series(
                "all",
                index=working.index,
                dtype="string",
            )
        else:
            groups = pd.qcut(
                values,
                q=min(n_bins, unique_count),
                duplicates="drop",
            ).astype("string")

            # Heavy ties can collapse quantile edges.
            # When that happens, keep one aggregate group.
            if groups.isna().any():
                groups = pd.Series(
                    "all",
                    index=working.index,
                    dtype="string",
                )

        grouped = working.assign(
            group=groups
        ).groupby("group", observed=True)

        summary = grouped.agg(
            samples=("actual", "size"),
            actual_positives=("actual", "sum"),
            false_positives=("is_fp", "sum"),
            false_negatives=("is_fn", "sum"),
        ).reset_index()

        summary["actual_negatives"] = (
            summary["samples"] - summary["actual_positives"]
        )

        summary["false_positive_rate"] = (
            summary["false_positives"]
            / summary["actual_negatives"].replace(0, np.nan)
        )

        summary["false_negative_rate"] = (
            summary["false_negatives"]
            / summary["actual_positives"].replace(0, np.nan)
        )

        summary.insert(0, "feature", feature)
        summaries.append(summary)

    return pd.concat(summaries, ignore_index=True)
