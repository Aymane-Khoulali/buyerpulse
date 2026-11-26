
"""Verify that bootstrap resampling preserves complete customers."""

import numpy as np

import src.bootstrap_comparison as bootstrap


def test_bootstrap_resamples_whole_customer_clusters(monkeypatch):
    # Three customers, each represented by two snapshots.
    customers = np.array([101, 101, 102, 102, 103, 103])
    labels = np.array([1, 0, 0, 1, 1, 0])

    reference = np.array([
        0.71, 0.21,
        0.31, 0.81,
        0.91, 0.41,
    ])

    candidate = np.array([
        0.72, 0.22,
        0.32, 0.82,
        0.92, 0.42,
    ])

    # First repetition: customers 103, 103, 101.
    # Second repetition: customers 102, 101, 102.
    predetermined_draws = [
        np.array([2, 2, 0]),
        np.array([1, 0, 1]),
    ]

    class ControlledRNG:
        def __init__(self):
            self.draw_index = 0

        def integers(self, low, high, size):
            assert low == 0
            assert high == 3
            assert size == 3

            draw = predetermined_draws[self.draw_index]
            self.draw_index += 1
            return draw

    rng = ControlledRNG()

    monkeypatch.setattr(
        bootstrap.np.random,
        "default_rng",
        lambda seed: rng,
    )

    original_ap = bootstrap.average_precision_score
    scoring_calls = []

    def record_ap(y_true, scores):
        scoring_calls.append(
            (
                np.asarray(y_true).copy(),
                np.asarray(scores).copy(),
            )
        )
        return original_ap(y_true, scores)

    monkeypatch.setattr(
        bootstrap,
        "average_precision_score",
        record_ap,
    )

    result = bootstrap.paired_cluster_bootstrap_ap(
        customer_ids=customers,
        y_true=labels,
        model_scores={
            "reference": reference,
            "candidate": candidate,
        },
        reference_model="reference",
        candidate_model="candidate",
        n_iterations=2,
        random_state=42,
    )

    # Two observed AP calculations, then two per repetition.
    assert len(scoring_calls) == 6

    first_rows = np.array([4, 5, 4, 5, 0, 1])
    second_rows = np.array([2, 3, 0, 1, 2, 3])

    expected_rows = [first_rows, second_rows]

    for iteration, row_indices in enumerate(expected_rows):
        reference_call = scoring_calls[2 + iteration * 2]
        candidate_call = scoring_calls[3 + iteration * 2]

        np.testing.assert_array_equal(
            reference_call[0],
            labels[row_indices],
        )

        np.testing.assert_array_equal(
            candidate_call[0],
            labels[row_indices],
        )

        np.testing.assert_array_equal(
            reference_call[1],
            reference[row_indices],
        )

        np.testing.assert_array_equal(
            candidate_call[1],
            candidate[row_indices],
        )

    assert rng.draw_index == 2
    assert result["unique_customers"] == 3
    assert result["valid_iterations"] == 2
    assert result["skipped_single_class"] == 0
