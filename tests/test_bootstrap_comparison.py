
"""Unit tests for BuyerPulse paired customer bootstrap."""

import numpy as np
import pytest

from sklearn.metrics import average_precision_score

from src.bootstrap_comparison import (
    paired_cluster_bootstrap_ap,
)


def make_example():
    """Return synthetic data with repeated customer snapshots."""
    customers = np.array([
        101, 101,
        102, 102,
        103, 103,
        104, 104,
        105, 105,
        106, 106,
    ])

    labels = np.array([
        1, 0,
        0, 1,
        1, 0,
        0, 1,
        1, 0,
        0, 1,
    ])

    scores = {
        "reference": np.array([
            0.80, 0.95,
            0.35, 0.65,
            0.70, 0.30,
            0.45, 0.60,
            0.75, 0.20,
            0.40, 0.55,
        ]),
        "candidate": np.array([
            0.90, 0.10,
            0.20, 0.85,
            0.88, 0.15,
            0.25, 0.82,
            0.92, 0.12,
            0.18, 0.86,
        ]),
    }

    return customers, labels, scores


def run_example(**kwargs):
    customers, labels, scores = make_example()

    return paired_cluster_bootstrap_ap(
        customer_ids=customers,
        y_true=labels,
        model_scores=scores,
        reference_model="reference",
        candidate_model="candidate",
        n_iterations=100,
        random_state=42,
        **kwargs,
    )


def test_bootstrap_returns_expected_fields():
    result = run_example()

    expected = {
        "reference_model",
        "candidate_model",
        "validation_samples",
        "unique_customers",
        "reference_ap",
        "candidate_ap",
        "observed_ap_difference",
        "confidence_level",
        "ci_lower",
        "ci_upper",
        "bootstrap_mean_difference",
        "bootstrap_positive_fraction",
        "requested_iterations",
        "valid_iterations",
        "skipped_single_class",
        "random_state",
    }

    assert expected.issubset(result)


def test_customer_clusters_counted_correctly():
    result = run_example()

    assert result["validation_samples"] == 12
    assert result["unique_customers"] == 6


def test_observed_ap_matches_sklearn():
    customers, labels, scores = make_example()

    result = run_example()

    expected_reference = average_precision_score(
        labels, scores["reference"]
    )

    expected_candidate = average_precision_score(
        labels, scores["candidate"]
    )

    assert result["reference_ap"] == pytest.approx(
        expected_reference
    )

    assert result["candidate_ap"] == pytest.approx(
        expected_candidate
    )

    assert result["observed_ap_difference"] == pytest.approx(
        expected_candidate - expected_reference
    )


def test_results_are_reproducible():
    first = run_example()
    second = run_example()

    assert first == second


def test_candidate_outperforms_reference():
    result = run_example()

    assert result["observed_ap_difference"] > 0
    assert result["bootstrap_positive_fraction"] >= 0


def test_confidence_interval_is_ordered():
    result = run_example()

    assert result["ci_lower"] <= result["ci_upper"]
    assert np.isfinite(result["ci_lower"])
    assert np.isfinite(result["ci_upper"])


def test_bootstrap_iterations_reconcile():
    result = run_example()

    assert (
        result["valid_iterations"]
        + result["skipped_single_class"]
        == result["requested_iterations"]
    )


def test_returned_statistics_are_aggregate_only():
    result = run_example()

    forbidden = {
        "customer_ids",
        "customer_indices",
        "sampled_rows",
        "bootstrap_differences",
        "predictions",
        "y_true",
        "model_scores",
    }

    assert forbidden.isdisjoint(result)


def test_identical_model_scores_produce_zero_difference():
    customers, labels, scores = make_example()

    scores["candidate"] = scores["reference"].copy()

    result = paired_cluster_bootstrap_ap(
        customers,
        labels,
        scores,
        "reference",
        "candidate",
        n_iterations=50,
    )

    assert result["observed_ap_difference"] == pytest.approx(0)
    assert result["ci_lower"] == pytest.approx(0)
    assert result["ci_upper"] == pytest.approx(0)


def test_rejects_missing_customer_id():
    customers, labels, scores = make_example()

    customers = customers.astype(float)
    customers[0] = np.nan

    with pytest.raises(ValueError, match="Customer IDs"):
        paired_cluster_bootstrap_ap(
            customers,
            labels,
            scores,
            "reference",
            "candidate",
        )


def test_rejects_nonbinary_labels():
    customers, labels, scores = make_example()
    labels[0] = 2

    with pytest.raises(ValueError, match="Labels"):
        paired_cluster_bootstrap_ap(
            customers,
            labels,
            scores,
            "reference",
            "candidate",
        )


def test_rejects_single_class_validation():
    customers, labels, scores = make_example()

    labels[:] = 1

    with pytest.raises(ValueError, match="both target classes"):
        paired_cluster_bootstrap_ap(
            customers,
            labels,
            scores,
            "reference",
            "candidate",
        )


def test_rejects_invalid_probabilities():
    customers, labels, scores = make_example()

    scores["candidate"][0] = 1.5

    with pytest.raises(ValueError, match="finite probabilities"):
        paired_cluster_bootstrap_ap(
            customers,
            labels,
            scores,
            "reference",
            "candidate",
        )


def test_rejects_score_length_mismatch():
    customers, labels, scores = make_example()

    scores["candidate"] = scores["candidate"][:-1]

    with pytest.raises(ValueError, match="match label length"):
        paired_cluster_bootstrap_ap(
            customers,
            labels,
            scores,
            "reference",
            "candidate",
        )


def test_rejects_same_model_comparison():
    customers, labels, scores = make_example()

    with pytest.raises(ValueError, match="must differ"):
        paired_cluster_bootstrap_ap(
            customers,
            labels,
            scores,
            "reference",
            "reference",
        )


@pytest.mark.parametrize(
    "iterations",
    [0, 1, -5, True, 2.5],
)
def test_rejects_invalid_iteration_counts(iterations):
    customers, labels, scores = make_example()

    with pytest.raises(ValueError, match="n_iterations"):
        paired_cluster_bootstrap_ap(
            customers,
            labels,
            scores,
            "reference",
            "candidate",
            n_iterations=iterations,
        )


@pytest.mark.parametrize(
    "confidence",
    [0, 1, -0.2, 1.2, float("nan"), True],
)
def test_rejects_invalid_confidence_levels(confidence):
    customers, labels, scores = make_example()

    with pytest.raises(ValueError, match="confidence_level"):
        paired_cluster_bootstrap_ap(
            customers,
            labels,
            scores,
            "reference",
            "candidate",
            confidence_level=confidence,
        )


def test_rejects_negative_random_seed():
    customers, labels, scores = make_example()

    with pytest.raises(ValueError, match="random_state"):
        paired_cluster_bootstrap_ap(
            customers,
            labels,
            scores,
            "reference",
            "candidate",
            random_state=-1,
        )
