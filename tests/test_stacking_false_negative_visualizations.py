"""Tests for BuyerPulse Stacking false-negative visualizations."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import visualize_stacking_false_negatives as viz


SCORE_FILE = "stacking_validation_score_distribution.csv"
PROFILE_FILE = "stacking_false_negative_profiles.csv"
THRESHOLD_FILE = "stacking_validation_threshold_scenarios.csv"


def load_scores():
    return viz.load_table(
        SCORE_FILE,
        [
            "score_lower",
            "score_upper",
            "actual_positives",
            "actual_negatives",
            "evaluation_partition",
        ],
        10,
    )


def load_profiles():
    return viz.load_table(
        PROFILE_FILE,
        [
            "group",
            "feature",
            "median",
            "evaluation_partition",
        ],
        14,
    )


def load_thresholds():
    return viz.load_table(
        THRESHOLD_FILE,
        [
            "threshold",
            "precision",
            "recall",
            "fn",
            "fp",
            "scenario_type",
            "evaluation_partition",
        ],
        11,
    )


def assert_valid_png(path):
    assert path.is_file()
    assert path.stat().st_size > 1000
    assert path.read_bytes().startswith(
        b"\x89PNG\r\n\x1a\n"
    )


def test_all_three_real_tables_load():
    assert len(load_scores()) == 10
    assert len(load_profiles()) == 14
    assert len(load_thresholds()) == 11


def test_rejects_missing_table():
    with pytest.raises(FileNotFoundError):
        viz.load_table(
            "nonexistent_table.csv",
            ["evaluation_partition"],
            1,
        )


def test_rejects_missing_required_column():
    with pytest.raises(ValueError, match="missing columns"):
        viz.load_table(
            SCORE_FILE,
            ["missing_column"],
            10,
        )


def test_rejects_wrong_row_count():
    with pytest.raises(ValueError, match="expected"):
        viz.load_table(
            SCORE_FILE,
            ["evaluation_partition"],
            11,
        )


def test_rejects_non_validation_table(tmp_path, monkeypatch):
    monkeypatch.setattr(viz, "TABLE_DIR", tmp_path)

    pd.DataFrame({
        "evaluation_partition": ["test"],
        "value": [1],
    }).to_csv(
        tmp_path / "synthetic.csv",
        index=False,
    )

    with pytest.raises(ValueError, match="non-validation"):
        viz.load_table(
            "synthetic.csv",
            ["evaluation_partition", "value"],
            1,
        )


def test_score_distribution_png(tmp_path):
    output = tmp_path / "score_bands.png"

    result = viz.plot_score_distribution(
        load_scores(),
        output,
    )

    assert result == output
    assert_valid_png(output)


def test_profile_comparison_png(tmp_path):
    output = tmp_path / "profiles.png"

    result = viz.plot_positive_profiles(
        load_profiles(),
        output,
    )

    assert result == output
    assert_valid_png(output)


def test_threshold_sensitivity_png(tmp_path):
    output = tmp_path / "thresholds.png"

    result = viz.plot_threshold_scenarios(
        load_thresholds(),
        output,
    )

    assert result == output
    assert_valid_png(output)


def test_score_distribution_rejects_incorrect_totals(tmp_path):
    frame = load_scores()
    frame.loc[0, "actual_positives"] += 1

    with pytest.raises(ValueError, match="totals"):
        viz.plot_score_distribution(
            frame,
            tmp_path / "invalid.png",
        )


def test_profiles_reject_missing_group(tmp_path):
    frame = load_profiles()
    frame = frame.loc[
        frame["group"] == "false_negative"
    ]

    with pytest.raises(ValueError, match="groups"):
        viz.plot_positive_profiles(
            frame,
            tmp_path / "invalid.png",
        )


def test_profiles_reject_duplicate_records(tmp_path):
    frame = load_profiles()
    frame.loc[
        frame["group"].eq("true_positive")
        & frame["feature"].eq("frequency"),
        "group",
    ] = "false_negative"

    with pytest.raises(ValueError, match="Duplicate"):
        viz.plot_positive_profiles(
            frame,
            tmp_path / "invalid.png",
        )


def test_profiles_reject_nonfinite_median(tmp_path):
    frame = load_profiles()
    frame.loc[0, "median"] = np.inf

    with pytest.raises(ValueError, match="finite"):
        viz.plot_positive_profiles(
            frame,
            tmp_path / "invalid.png",
        )


def test_thresholds_reject_missing_frozen_scenario(tmp_path):
    frame = load_thresholds()
    frame = frame.loc[
        ~np.isclose(frame["threshold"], 0.50)
    ]

    with pytest.raises(ValueError, match="frozen"):
        viz.plot_threshold_scenarios(
            frame,
            tmp_path / "invalid.png",
        )


def test_thresholds_reject_modified_frozen_errors(tmp_path):
    frame = load_thresholds()

    frame.loc[
        np.isclose(frame["threshold"], 0.50),
        "fn",
    ] = 100

    with pytest.raises(ValueError, match="Frozen scenario"):
        viz.plot_threshold_scenarios(
            frame,
            tmp_path / "invalid.png",
        )


def test_thresholds_reject_invalid_precision(tmp_path):
    frame = load_thresholds()
    frame.loc[0, "precision"] = 1.5

    with pytest.raises(ValueError, match="Invalid"):
        viz.plot_threshold_scenarios(
            frame,
            tmp_path / "invalid.png",
        )


def test_existing_exported_figures_are_valid():
    names = [
        "stacking_false_negative_score_bands.png",
        "stacking_false_negative_profiles.png",
        "stacking_threshold_sensitivity.png",
    ]

    for name in names:
        assert_valid_png(viz.FIGURE_DIR / name)
