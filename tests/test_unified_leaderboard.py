"""Tests for BuyerPulse's unified validation leaderboard."""

from copy import deepcopy
from pathlib import Path

import pytest

from scripts import build_unified_leaderboard as leaderboard


def catalogs():
    """Load real, previously verified experiment catalogs."""
    tuning = leaderboard.load_catalog(
        leaderboard.TUNING_PATH
    )
    advanced = leaderboard.load_catalog(
        leaderboard.ADVANCED_PATH
    )
    return tuning, advanced


def test_real_catalogs_contain_22_records():
    tuning, advanced = catalogs()

    assert len(tuning) == 15
    assert len(advanced) == 7


def test_all_ten_models_are_represented():
    tuning, advanced = catalogs()
    records = leaderboard.build_leaderboard(tuning, advanced)

    assert len(records) == 10
    assert {r["model"] for r in records} == (
        leaderboard.EXPECTED_MODELS
    )


def test_results_are_ranked_by_average_precision():
    tuning, advanced = catalogs()
    records = leaderboard.build_leaderboard(tuning, advanced)

    scores = [r["average_precision"] for r in records]

    assert scores == sorted(scores, reverse=True)
    assert [r["rank"] for r in records] == list(range(1, 11))


def test_stacking_is_validation_ap_leader():
    tuning, advanced = catalogs()
    records = leaderboard.build_leaderboard(tuning, advanced)

    assert records[0]["model"] == "Chronological Stacking"
    assert records[0]["average_precision"] == pytest.approx(
        0.667131
    )
    assert records[0]["configuration_type"] == "baseline"


def test_logistic_regression_uses_best_tuned_configuration():
    tuning, advanced = catalogs()
    records = leaderboard.build_leaderboard(tuning, advanced)

    logistic = next(
        r for r in records
        if r["model"] == "Logistic Regression"
    )

    assert logistic["configuration_type"] == "tuned"
    assert logistic["configuration_summary"] == "C=10"
    assert logistic["average_precision"] == pytest.approx(
        0.646762
    )


def test_knn_uses_best_tuned_configuration():
    tuning, advanced = catalogs()
    records = leaderboard.build_leaderboard(tuning, advanced)

    knn = next(r for r in records if r["model"] == "KNN")

    assert knn["configuration_summary"] == "k=31, distance"
    assert knn["average_precision"] == pytest.approx(
        0.630841
    )


def test_all_results_are_validation_only():
    tuning, advanced = catalogs()
    records = leaderboard.build_leaderboard(tuning, advanced)

    assert all(
        r["evaluation_partition"] == "validation"
        for r in records
    )


@pytest.mark.parametrize(
    "invalid_value",
    ["nan", "inf", "-0.1", "1.1", "invalid"],
)
def test_invalid_ap_is_rejected(invalid_value):
    tuning, advanced = catalogs()
    tuning = deepcopy(tuning)

    tuning[0]["average_precision"] = invalid_value

    with pytest.raises(ValueError):
        leaderboard.build_leaderboard(tuning, advanced)


def test_test_partition_is_rejected():
    tuning, advanced = catalogs()
    advanced = deepcopy(advanced)

    advanced[0]["evaluation_partition"] = "test"

    with pytest.raises(ValueError, match="Non-validation"):
        leaderboard.build_leaderboard(tuning, advanced)


def test_missing_experiment_is_rejected():
    tuning, advanced = catalogs()

    with pytest.raises(ValueError, match="22 experiment"):
        leaderboard.build_leaderboard(tuning[:-1], advanced)


def test_unknown_model_is_rejected():
    tuning, advanced = catalogs()
    advanced = deepcopy(advanced)

    advanced[0]["model"] = "Unknown Model"

    with pytest.raises(ValueError, match="ten models"):
        leaderboard.build_leaderboard(tuning, advanced)


def test_malformed_configuration_json_is_rejected():
    tuning, advanced = catalogs()
    advanced = deepcopy(advanced)

    advanced[0]["configuration_json"] = "invalid-json"

    with pytest.raises(ValueError):
        leaderboard.build_leaderboard(tuning, advanced)


def test_missing_catalog_file_is_rejected(tmp_path):
    missing = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):
        leaderboard.load_catalog(missing)


def test_output_schema_matches_documented_fields():
    tuning, advanced = catalogs()
    records = leaderboard.build_leaderboard(tuning, advanced)

    assert all(
        set(record) == set(leaderboard.FIELDNAMES)
        for record in records
    )
