
"""Paired customer-clustered bootstrap for validation AP differences.

All inputs must come from the validation partition.

Customers are sampled with replacement, preserving all their
snapshots. Candidate models are compared on identical resamples.

This module does not train models, access datasets, or save
customer-level outputs.
"""

import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score


RANDOM_STATE = 42
DEFAULT_BOOTSTRAP_ITERATIONS = 1000
DEFAULT_CONFIDENCE_LEVEL = 0.95


def paired_cluster_bootstrap_ap(
    customer_ids,
    y_true,
    model_scores,
    reference_model,
    candidate_model,
    n_iterations=DEFAULT_BOOTSTRAP_ITERATIONS,
    confidence_level=DEFAULT_CONFIDENCE_LEVEL,
    random_state=RANDOM_STATE,
):
    """Estimate a paired, customer-clustered AP difference.

    The difference is candidate AP minus reference AP.

    Returns aggregate statistics only. The returned confidence
    interval is percentile-based and describes resampling
    uncertainty conditional on the supplied validation predictions.
    """

    if (
        isinstance(n_iterations, (bool, np.bool_))
        or not isinstance(n_iterations, (int, np.integer))
        or n_iterations < 2
    ):
        raise ValueError(
            "n_iterations must be an integer >= 2."
        )

    if (
        isinstance(confidence_level, (bool, np.bool_))
        or not isinstance(
            confidence_level,
            (int, float, np.number),
        )
        or not np.isfinite(confidence_level)
        or not 0 < confidence_level < 1
    ):
        raise ValueError(
            "confidence_level must be strictly between 0 and 1."
        )

    if (
        isinstance(random_state, (bool, np.bool_))
        or not isinstance(random_state, (int, np.integer))
        or random_state < 0
    ):
        raise ValueError(
            "random_state must be a nonnegative integer."
        )

    if (
        not isinstance(model_scores, dict)
        or not model_scores
    ):
        raise ValueError(
            "model_scores must be a nonempty dictionary."
        )

    if (
        reference_model not in model_scores
        or candidate_model not in model_scores
    ):
        raise ValueError(
            "Both requested models must be present."
        )

    if reference_model == candidate_model:
        raise ValueError(
            "Reference and candidate models must differ."
        )

    customers = np.asarray(customer_ids)
    labels = np.asarray(y_true)

    if customers.ndim != 1 or labels.ndim != 1:
        raise ValueError(
            "Customer IDs and labels must be one-dimensional."
        )

    n_samples = len(labels)

    if (
        n_samples == 0
        or len(customers) != n_samples
    ):
        raise ValueError(
            "Customer IDs and labels must have matching "
            "nonzero lengths."
        )

    if pd.isna(customers).any():
        raise ValueError(
            "Customer IDs cannot be missing."
        )

    if (
        pd.isna(labels).any()
        or not np.isin(labels, [0, 1]).all()
    ):
        raise ValueError(
            "Labels must contain only 0 and 1."
        )

    labels = labels.astype(int)

    if np.unique(labels).size != 2:
        raise ValueError(
            "The original validation data must contain "
            "both target classes."
        )

    validated_scores = {}

    for name, values in model_scores.items():
        if not isinstance(name, str) or not name:
            raise ValueError(
                "Model names must be nonempty strings."
            )

        scores = np.asarray(values)

        if scores.ndim != 1 or len(scores) != n_samples:
            raise ValueError(
                f"{name}: scores must match label length."
            )

        try:
            scores = scores.astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{name}: scores must be numeric."
            ) from exc

        if (
            not np.isfinite(scores).all()
            or ((scores < 0) | (scores > 1)).any()
        ):
            raise ValueError(
                f"{name}: scores must be finite probabilities."
            )

        validated_scores[name] = scores

    reference_scores = validated_scores[reference_model]
    candidate_scores = validated_scores[candidate_model]

    observed_reference_ap = float(
        average_precision_score(labels, reference_scores)
    )

    observed_candidate_ap = float(
        average_precision_score(labels, candidate_scores)
    )

    observed_difference = (
        observed_candidate_ap - observed_reference_ap
    )

    # Factorize IDs so each unique customer becomes one cluster.
    cluster_codes, unique_customers = pd.factorize(
        customers,
        sort=False,
    )

    n_customers = len(unique_customers)

    # Each bootstrap draw includes every snapshot belonging
    # to the selected customer, including repeated selections.
    customer_indices = [
        np.flatnonzero(cluster_codes == customer_index)
        for customer_index in range(n_customers)
    ]

    rng = np.random.default_rng(random_state)

    bootstrap_differences = []
    skipped_single_class = 0

    for _ in range(n_iterations):
        sampled_customers = rng.integers(
            low=0,
            high=n_customers,
            size=n_customers,
        )

        sampled_rows = np.concatenate(
            [
                customer_indices[index]
                for index in sampled_customers
            ]
        )

        sampled_labels = labels[sampled_rows]

        if np.unique(sampled_labels).size != 2:
            skipped_single_class += 1
            continue

        reference_ap = average_precision_score(
            sampled_labels,
            reference_scores[sampled_rows],
        )

        candidate_ap = average_precision_score(
            sampled_labels,
            candidate_scores[sampled_rows],
        )

        bootstrap_differences.append(
            float(candidate_ap - reference_ap)
        )

    if len(bootstrap_differences) < 2:
        raise ValueError(
            "Too few valid bootstrap repetitions."
        )

    differences = np.asarray(
        bootstrap_differences,
        dtype=float,
    )

    alpha = 1.0 - confidence_level

    ci_lower, ci_upper = np.quantile(
        differences,
        [alpha / 2.0, 1.0 - alpha / 2.0],
    )

    return {
        "reference_model": reference_model,
        "candidate_model": candidate_model,
        "validation_samples": int(n_samples),
        "unique_customers": int(n_customers),
        "reference_ap": observed_reference_ap,
        "candidate_ap": observed_candidate_ap,
        "observed_ap_difference": float(
            observed_difference
        ),
        "confidence_level": float(confidence_level),
        "ci_lower": float(ci_lower),
        "ci_upper": float(ci_upper),
        "bootstrap_mean_difference": float(
            differences.mean()
        ),
        "bootstrap_positive_fraction": float(
            np.mean(differences > 0)
        ),
        "requested_iterations": int(n_iterations),
        "valid_iterations": int(len(differences)),
        "skipped_single_class": int(
            skipped_single_class
        ),
        "random_state": int(random_state),
    }
