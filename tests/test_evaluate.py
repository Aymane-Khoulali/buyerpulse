
"""Synthetic tests for BuyerPulse model evaluation."""

import numpy as np
import pandas as pd
import pytest

from src.evaluate import (
    evaluate_binary_classifier,
    precision_recall_curve_data,
    compare_classifiers,
    class_balance_summary,
    error_analysis_summary,
)


def make_validation_frame():
    """Create synthetic validation predictions and features."""
    return pd.DataFrame({
        "Customer ID": [101, 102, 103, 104, 105, 106],
        "ObservationDate": pd.to_datetime([
            "2011-04-01",
            "2011-04-01",
            "2011-04-01",
            "2011-05-01",
            "2011-05-01",
            "2011-05-01",
        ]),
        "partition": ["validation"] * 6,
        "repeat_purchase_60d": [1, 0, 1, 0, 1, 0],
        "recency_days": [5, 15, 30, 60, 90, 120],
        "frequency": [1, 2, 3, 4, 5, 6],
        "monetary": [20, 50, 100, 200, 500, 1000],
        "logistic_score": [0.9, 0.2, 0.8, 0.1, 0.7, 0.3],
        "tree_score": [0.7, 0.6, 0.4, 0.3, 0.2, 0.1],
    })


def test_perfect_classifier():
    """Perfect ranking and classification produce perfect metrics."""
    result = evaluate_binary_classifier(
        [0, 1, 0, 1],
        [0.1, 0.9, 0.2, 0.8],
    )

    assert result["average_precision"] == pytest.approx(1.0)
    assert result["roc_auc"] == pytest.approx(1.0)
    assert result["precision"] == pytest.approx(1.0)
    assert result["recall"] == pytest.approx(1.0)
    assert result["f1"] == pytest.approx(1.0)
    assert result["fp"] == 0
    assert result["fn"] == 0
    assert result["tp"] == 2
    assert result["tn"] == 2


def test_known_confusion_matrix():
    """Verify true/false positive and negative counts."""
    result = evaluate_binary_classifier(
        [0, 0, 1, 1],
        [0.8, 0.2, 0.3, 0.9],
    )

    assert result["tn"] == 1
    assert result["fp"] == 1
    assert result["fn"] == 1
    assert result["tp"] == 1
    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(0.5)
    assert result["f1"] == pytest.approx(0.5)


def test_average_precision_uses_scores():
    """AP must use ranking scores rather than binary predictions."""
    result = evaluate_binary_classifier(
        [1, 0, 1, 0],
        [0.9, 0.8, 0.7, 0.1],
    )

    assert result["average_precision"] == pytest.approx(
        (1.0 + 2.0 / 3.0) / 2.0
    )


def test_random_ap_reference_is_prevalence():
    """Reference AP equals positive-class prevalence."""
    result = evaluate_binary_classifier(
        [1, 0, 0, 0],
        [0.8, 0.4, 0.3, 0.2],
    )

    assert result["random_ap_reference"] == pytest.approx(0.25)


def test_custom_threshold():
    """Threshold-dependent predictions can use a fixed threshold."""
    result = evaluate_binary_classifier(
        [1, 0],
        [0.6, 0.4],
        threshold=0.7,
    )

    assert result["tp"] == 0
    assert result["fn"] == 1
    assert result["tn"] == 1
    assert result["fp"] == 0


@pytest.mark.parametrize(
    "invalid_scores",
    [
        [-0.1, 0.7],
        [0.2, 1.1],
        [0.2, np.nan],
        [0.2, np.inf],
        ["invalid", "score"],
    ],
)
def test_invalid_probabilities_rejected(invalid_scores):
    """Non-numeric, non-finite, or out-of-range scores fail."""
    with pytest.raises(ValueError):
        evaluate_binary_classifier([0, 1], invalid_scores)


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1, np.nan, True, "0.5"],
)
def test_invalid_threshold_rejected(threshold):
    """Decision thresholds must be finite numeric values in [0,1]."""
    with pytest.raises(ValueError):
        evaluate_binary_classifier(
            [0, 1],
            [0.2, 0.8],
            threshold=threshold,
        )


def test_invalid_targets_rejected():
    """Only binary target values are accepted."""
    with pytest.raises(ValueError):
        evaluate_binary_classifier(
            [0, 2],
            [0.2, 0.8],
        )


def test_mismatched_lengths_rejected():
    """Labels and scores must have identical lengths."""
    with pytest.raises(ValueError):
        evaluate_binary_classifier(
            [0, 1, 0],
            [0.2, 0.8],
        )


def test_single_class_roc_auc_undefined():
    """ROC-AUC is undefined without both target classes."""
    result = evaluate_binary_classifier(
        [0, 0, 0],
        [0.1, 0.2, 0.3],
    )

    assert np.isnan(result["roc_auc"])
    assert result["positives"] == 0


def test_precision_recall_curve():
    """PR curve coordinates must be internally consistent."""
    result = precision_recall_curve_data(
        [0, 1, 0, 1],
        [0.1, 0.9, 0.2, 0.8],
    )

    assert result["average_precision"] == pytest.approx(1.0)
    assert len(result["precision"]) == len(result["recall"])
    assert len(result["precision"]) == len(result["thresholds"]) + 1

    assert np.all(
        (result["precision"] >= 0)
        & (result["precision"] <= 1)
    )
    assert np.all(
        (result["recall"] >= 0)
        & (result["recall"] <= 1)
    )


def test_class_balance_summary():
    """Partition prevalence and reference AP must reconcile."""
    frame = pd.DataFrame({
        "partition": [
            "train", "train",
            "validation", "validation",
            "validation", "validation",
        ],
        "repeat_purchase_60d": [1, 0, 1, 0, 0, 0],
    })

    result = class_balance_summary(frame).set_index("partition")

    assert result.loc["train", "samples"] == 2
    assert result.loc["train", "positive_rate"] == pytest.approx(0.5)
    assert result.loc[
        "validation", "random_ap_reference"
    ] == pytest.approx(0.25)


def test_unknown_partition_rejected():
    """Unknown partitions must not enter reporting."""
    frame = pd.DataFrame({
        "partition": ["unknown"],
        "repeat_purchase_60d": [1],
    })

    with pytest.raises(ValueError):
        class_balance_summary(frame)


def test_model_comparison_ranks_best_ap_first():
    """All models use identical validation samples and labels."""
    frame = make_validation_frame()

    result = compare_classifiers(
        frame,
        ["tree_score", "logistic_score"],
    )

    assert result["model"].tolist() == [
        "logistic_score",
        "tree_score",
    ]
    assert result["samples"].tolist() == [6, 6]
    assert result.iloc[0]["average_precision"] == pytest.approx(
        1.0
    )


@pytest.mark.parametrize(
    "forbidden_partition",
    ["train", "test", "embargo"],
)
def test_model_comparison_rejects_nonvalidation(
    forbidden_partition,
):
    """Model selection must exclude train, test, and embargo rows."""
    frame = make_validation_frame()
    frame.loc[0, "partition"] = forbidden_partition

    with pytest.raises(ValueError, match="validation-only"):
        compare_classifiers(frame, ["logistic_score"])


def test_model_comparison_rejects_duplicate_keys():
    """Repeated customer-snapshot pairs must be rejected."""
    frame = make_validation_frame()
    frame.loc[1, "Customer ID"] = frame.loc[0, "Customer ID"]

    with pytest.raises(ValueError, match="Duplicate"):
        compare_classifiers(frame, ["logistic_score"])


def test_model_comparison_rejects_missing_scores():
    """Missing predictions cannot silently reduce sample counts."""
    frame = make_validation_frame()
    frame.loc[0, "logistic_score"] = np.nan

    with pytest.raises(ValueError):
        compare_classifiers(frame, ["logistic_score"])


def test_model_comparison_rejects_duplicate_models():
    """A model cannot be compared twice using the same column."""
    frame = make_validation_frame()

    with pytest.raises(ValueError):
        compare_classifiers(
            frame,
            ["logistic_score", "logistic_score"],
        )


def test_error_analysis_returns_aggregate_data():
    """FP/FN analysis must not expose customer-level records."""
    frame = make_validation_frame()

    result = error_analysis_summary(
        frame,
        "tree_score",
        n_bins=3,
    )

    assert set(result["feature"]) == {
        "recency_days",
        "frequency",
        "monetary",
    }

    assert "Customer ID" not in result.columns
    assert "ObservationDate" not in result.columns
    assert "actual" not in result.columns
    assert "predicted" not in result.columns


def test_error_analysis_counts_reconcile():
    """Feature-level error totals must match classifier errors."""
    frame = make_validation_frame()

    metrics = evaluate_binary_classifier(
        frame["repeat_purchase_60d"],
        frame["tree_score"],
    )

    result = error_analysis_summary(
        frame,
        "tree_score",
        n_bins=3,
    )

    for feature in (
        "recency_days",
        "frequency",
        "monetary",
    ):
        subset = result.loc[result["feature"] == feature]

        assert subset["samples"].sum() == len(frame)
        assert subset["false_positives"].sum() == metrics["fp"]
        assert subset["false_negatives"].sum() == metrics["fn"]


def test_error_analysis_constant_feature():
    """Constant features must not break binning."""
    frame = make_validation_frame()
    frame["recency_days"] = 10

    result = error_analysis_summary(
        frame,
        "tree_score",
    )

    recency = result.loc[
        result["feature"] == "recency_days"
    ]

    assert len(recency) == 1
    assert recency.iloc[0]["samples"] == len(frame)


def test_error_analysis_rejects_test_rows():
    """Error analysis cannot accidentally use held-out test rows."""
    frame = make_validation_frame()
    frame["partition"] = "test"

    with pytest.raises(ValueError, match="validation-only"):
        error_analysis_summary(
            frame,
            "tree_score",
        )


def test_all_negative_average_precision():
    """All-negative labels receive AP 0 under our convention."""
    result = evaluate_binary_classifier(
        [0, 0, 0],
        [0.1, 0.5, 0.9],
    )

    assert result["average_precision"] == pytest.approx(0.0)
    assert np.isnan(result["roc_auc"])
    assert result["random_ap_reference"] == pytest.approx(0.0)


def test_all_positive_average_precision():
    """All-positive labels receive AP 1 under our convention."""
    result = evaluate_binary_classifier(
        [1, 1, 1],
        [0.1, 0.5, 0.9],
    )

    assert result["average_precision"] == pytest.approx(1.0)
    assert np.isnan(result["roc_auc"])
    assert result["random_ap_reference"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "labels,expected_ap",
    [
        ([0, 0, 0], 0.0),
        ([1, 1, 1], 1.0),
    ],
)
def test_single_class_pr_curve_unavailable(labels, expected_ap):
    """Single-class PR curves are explicitly marked unavailable."""
    result = precision_recall_curve_data(
        labels,
        [0.1, 0.5, 0.9],
    )

    assert result["curve_defined"] is False
    assert len(result["precision"]) == 0
    assert len(result["recall"]) == 0
    assert len(result["thresholds"]) == 0
    assert result["average_precision"] == pytest.approx(expected_ap)
