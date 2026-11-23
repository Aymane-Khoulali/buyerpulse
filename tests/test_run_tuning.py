
"""Tests for BuyerPulse's reproducible tuning CLI runner."""

from unittest.mock import patch

import pandas as pd

from scripts import run_tuning as tuning_script


def _sample_results():
    """Build synthetic aggregate tuning results."""
    return pd.DataFrame(
        [
            {
                "model": "logistic_regression",
                "candidate": 1,
                "parameters": "{'classifier__C': 1.0}",
                "average_precision": 0.65,
                "roc_auc": 0.80,
                "f1": 0.57,
            },
            {
                "model": "knn",
                "candidate": 1,
                "parameters": "{'classifier__n_neighbors': 31}",
                "average_precision": 0.63,
                "roc_auc": 0.78,
                "f1": 0.56,
            },
            {
                "model": "decision_tree",
                "candidate": 1,
                "parameters": "{'classifier__max_depth': 7}",
                "average_precision": 0.62,
                "roc_auc": 0.77,
                "f1": 0.53,
            },
        ]
    )


def test_runner_uses_expected_dataset_path():
    assert str(tuning_script.DATASET_PATH) == (
        "data/processed/buyerpulse_training.csv"
    )


def test_runner_invokes_tuning_and_selection(capsys):
    synthetic_results = _sample_results()

    with (
        patch.object(
            tuning_script.pd,
            "read_csv",
            return_value=pd.DataFrame({"dummy": [1]}),
        ) as read_mock,
        patch.object(
            tuning_script,
            "run_tuning",
            return_value=synthetic_results,
        ) as tuning_mock,
        patch.object(
            tuning_script,
            "select_best_per_model",
            return_value=synthetic_results,
        ) as selection_mock,
    ):
        tuning_script.main()

    read_mock.assert_called_once_with(
        tuning_script.DATASET_PATH
    )
    tuning_mock.assert_called_once()
    selection_mock.assert_called_once_with(
        synthetic_results
    )

    output = capsys.readouterr().out

    assert "CONTROLLED MODEL TUNING" in output
    assert "Candidates evaluated: 3" in output
    assert "BEST CANDIDATE PER MODEL" in output


def test_runner_displays_all_model_names(capsys):
    synthetic_results = _sample_results()

    with (
        patch.object(
            tuning_script.pd,
            "read_csv",
            return_value=pd.DataFrame(),
        ),
        patch.object(
            tuning_script,
            "run_tuning",
            return_value=synthetic_results,
        ),
        patch.object(
            tuning_script,
            "select_best_per_model",
            return_value=synthetic_results,
        ),
    ):
        tuning_script.main()

    output = capsys.readouterr().out

    assert "logistic_regression" in output
    assert "knn" in output
    assert "decision_tree" in output


def test_runner_does_not_export_predictions(
    monkeypatch,
    capsys,
):
    synthetic_results = _sample_results()

    def forbidden_export(*args, **kwargs):
        raise AssertionError(
            "Tuning runner must not export customer data."
        )

    monkeypatch.setattr(
        pd.DataFrame,
        "to_csv",
        forbidden_export,
    )

    with (
        patch.object(
            tuning_script.pd,
            "read_csv",
            return_value=pd.DataFrame(),
        ),
        patch.object(
            tuning_script,
            "run_tuning",
            return_value=synthetic_results,
        ),
        patch.object(
            tuning_script,
            "select_best_per_model",
            return_value=synthetic_results,
        ),
    ):
        tuning_script.main()

    output = capsys.readouterr().out

    assert "No customer-level predictions were exported." in output
