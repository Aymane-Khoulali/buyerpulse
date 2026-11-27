"""Tests for the Stacking permutation-importance figure."""

import csv

import pytest

from scripts import visualize_stacking_permutation_importance as viz
from src.model import FEATURE_COLUMNS


def valid_rows():
    """Create synthetic results in descending importance order."""
    return [
        {
            "rank": str(index),
            "feature": feature,
            "baseline_average_precision": "0.65",
            "mean_ap_decrease": str(0.08 - index * 0.01),
            "std_ap_decrease": "0.002",
            "repeats": "5",
            "evaluation_partition": "validation",
        }
        for index, feature in enumerate(FEATURE_COLUMNS, start=1)
    ]


def write_csv(tmp_path, rows):
    path = tmp_path / "importance.csv"

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0]),
        )
        writer.writeheader()
        writer.writerows(rows)

    return path


def test_loads_seven_valid_features(tmp_path):
    records = viz.load_importance_results(
        write_csv(tmp_path, valid_rows())
    )

    assert len(records) == 7
    assert {r["feature"] for r in records} == set(
        FEATURE_COLUMNS
    )


def test_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        viz.load_importance_results(
            tmp_path / "missing.csv"
        )


def test_rejects_missing_feature(tmp_path):
    with pytest.raises(ValueError, match="seven"):
        viz.load_importance_results(
            write_csv(tmp_path, valid_rows()[:-1])
        )


def test_rejects_wrong_rank_order(tmp_path):
    rows = valid_rows()
    rows[0]["rank"] = "2"

    with pytest.raises(ValueError, match="ranks"):
        viz.load_importance_results(
            write_csv(tmp_path, rows)
        )


def test_rejects_test_partition(tmp_path):
    rows = valid_rows()
    rows[0]["evaluation_partition"] = "test"

    with pytest.raises(ValueError, match="validation"):
        viz.load_importance_results(
            write_csv(tmp_path, rows)
        )


def test_rejects_wrong_repeat_count(tmp_path):
    rows = valid_rows()
    rows[0]["repeats"] = "3"

    with pytest.raises(ValueError, match="five"):
        viz.load_importance_results(
            write_csv(tmp_path, rows)
        )


@pytest.mark.parametrize("invalid", ["nan", "inf", "-inf"])
def test_rejects_nonfinite_mean(tmp_path, invalid):
    rows = valid_rows()
    rows[0]["mean_ap_decrease"] = invalid

    with pytest.raises(ValueError, match="finite"):
        viz.load_importance_results(
            write_csv(tmp_path, rows)
        )


def test_rejects_negative_standard_deviation(tmp_path):
    rows = valid_rows()
    rows[0]["std_ap_decrease"] = "-0.01"

    with pytest.raises(ValueError, match="negative"):
        viz.load_importance_results(
            write_csv(tmp_path, rows)
        )


def test_rejects_inconsistent_baseline(tmp_path):
    rows = valid_rows()
    rows[0]["baseline_average_precision"] = "0.70"

    with pytest.raises(ValueError, match="consistent"):
        viz.load_importance_results(
            write_csv(tmp_path, rows)
        )


def test_rejects_unsorted_results(tmp_path):
    rows = valid_rows()
    rows[0]["mean_ap_decrease"] = "0.001"

    with pytest.raises(ValueError, match="ranked"):
        viz.load_importance_results(
            write_csv(tmp_path, rows)
        )


def test_generates_valid_png(tmp_path):
    records = viz.load_importance_results(
        write_csv(tmp_path, valid_rows())
    )

    output = tmp_path / "importance.png"

    result = viz.create_importance_figure(
        records,
        output,
    )

    assert result == output
    assert output.is_file()
    assert output.stat().st_size > 1000
    assert output.read_bytes().startswith(
        b"\x89PNG\r\n\x1a\n"
    )


def test_real_importance_csv_loads():
    records = viz.load_importance_results()

    assert len(records) == 7
    assert records[0]["feature"] == "frequency"


def test_real_figure_exists():
    path = viz.OUTPUT_PATH

    assert path.is_file()
    assert path.stat().st_size > 10_000
    assert path.read_bytes().startswith(
        b"\x89PNG\r\n\x1a\n"
    )
