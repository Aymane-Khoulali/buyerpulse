"""Tests for BuyerPulse experimental feature ablation.

Uses saved aggregate validation results without fitting models.
"""

import csv

import numpy as np
import pytest

from scripts import analyze_experimental_feature_ablation as ablation


INTEGER_FIELDS = (
    "feature_count",
    "training_snapshots",
    "validation_snapshots",
    "random_state",
    "tn",
    "fp",
    "fn",
    "tp",
)

FLOAT_FIELDS = (
    "classification_threshold",
    "average_precision",
    "roc_auc",
    "precision",
    "recall",
    "f1",
    "ap_delta_vs_original_7",
)


def load_results():
    """Load existing aggregate results with numeric types."""
    with ablation.OUTPUT_PATH.open(
        newline="", encoding="utf-8"
    ) as handle:
        rows = list(csv.DictReader(handle))

    for row in rows:
        for field in INTEGER_FIELDS:
            row[field] = int(row[field])

        for field in FLOAT_FIELDS:
            row[field] = float(row[field])

    return rows


def test_feature_set_definitions_are_valid():
    ablation.validate_feature_sets()


def test_five_feature_sets_are_defined():
    assert len(ablation.FEATURE_SETS) == 5

    assert set(ablation.FEATURE_SETS) == {
        "original_7",
        "plus_interval_variability",
        "plus_recent_spending",
        "plus_customer_tenure",
        "experimental_10",
    }


def test_original_features_remain_unchanged():
    for features in ablation.FEATURE_SETS.values():
        assert features[:7] == ablation.ORIGINAL_FEATURES


def test_each_single_feature_ablation_has_eight_features():
    for name, features in ablation.FEATURE_SETS.items():
        if name.startswith("plus_"):
            assert len(features) == 8


def test_rejects_unauthorized_feature(monkeypatch):
    modified = dict(ablation.FEATURE_SETS)

    modified["plus_recent_spending"] = (
        ablation.ORIGINAL_FEATURES + ["future_purchase_count"]
    )

    monkeypatch.setattr(ablation, "FEATURE_SETS", modified)

    with pytest.raises(ValueError, match="unauthorized"):
        ablation.validate_feature_sets()


def test_rejects_duplicate_feature(monkeypatch):
    modified = dict(ablation.FEATURE_SETS)

    modified["plus_recent_spending"] = (
        ablation.ORIGINAL_FEATURES
        + [ablation.ORIGINAL_FEATURES[0]]
    )

    monkeypatch.setattr(ablation, "FEATURE_SETS", modified)

    with pytest.raises(ValueError, match="duplicate"):
        ablation.validate_feature_sets()


def test_rejects_changed_original_feature_order(monkeypatch):
    modified = dict(ablation.FEATURE_SETS)

    modified["plus_recent_spending"] = (
        list(reversed(ablation.ORIGINAL_FEATURES))
        + ["monetary_90d"]
    )

    monkeypatch.setattr(ablation, "FEATURE_SETS", modified)

    with pytest.raises(ValueError, match="order changed"):
        ablation.validate_feature_sets()


def test_real_ablation_table_has_ten_rows():
    rows = load_results()

    assert len(rows) == 10

    assert len({
        (row["model"], row["feature_set"])
        for row in rows
    }) == 10


def test_real_ablation_results_pass_validation():
    ablation.validate_results(load_results())


def test_real_ablation_reproduces_previous_comparison():
    ablation.verify_existing_comparison(load_results())


def test_all_results_are_validation_only():
    rows = load_results()

    assert all(
        row["evaluation_partition"] == "validation"
        for row in rows
    )

    assert all(
        row["training_snapshots"] == 32873
        and row["validation_snapshots"] == 9538
        for row in rows
    )


def test_baseline_ap_differences_are_zero():
    rows = load_results()

    baselines = [
        row for row in rows
        if row["feature_set"] == "original_7"
    ]

    assert len(baselines) == 2

    for row in baselines:
        assert row["ap_delta_vs_original_7"] == pytest.approx(0)


def test_saved_ap_differences_are_consistent():
    rows = load_results()

    for model_name in ablation.MODEL_FACTORIES:
        baseline = next(
            row for row in rows
            if row["model"] == model_name
            and row["feature_set"] == "original_7"
        )

        for row in rows:
            if row["model"] != model_name:
                continue

            expected_delta = (
                row["average_precision"]
                - baseline["average_precision"]
            )

            assert row["ap_delta_vs_original_7"] == pytest.approx(
                expected_delta,
                abs=1e-12,
            )


def test_interval_variability_has_highest_rf_ap():
    rows = [
        row for row in load_results()
        if row["model"] == "Random Forest"
    ]

    best = max(
        rows,
        key=lambda row: row["average_precision"],
    )

    assert best["feature_set"] == "plus_interval_variability"


def test_rejects_non_validation_results():
    rows = load_results()
    rows[0]["evaluation_partition"] = "test"

    with pytest.raises(ValueError, match="Forbidden"):
        ablation.validate_results(rows)


def test_rejects_changed_threshold():
    rows = load_results()
    rows[0]["classification_threshold"] = 0.3

    with pytest.raises(ValueError, match="Threshold changed"):
        ablation.validate_results(rows)


def test_rejects_incorrect_confusion_matrix():
    rows = load_results()
    rows[0]["fn"] += 1

    with pytest.raises(ValueError, match="Confusion matrix"):
        ablation.validate_results(rows)


def test_rejects_nonfinite_ap_difference():
    rows = load_results()
    rows[0]["ap_delta_vs_original_7"] = np.nan

    with pytest.raises(ValueError, match="Invalid AP"):
        ablation.validate_results(rows)


def test_rejects_duplicate_configuration():
    rows = load_results()
    rows[1] = rows[0].copy()

    with pytest.raises(ValueError, match="Duplicate"):
        ablation.validate_results(rows)


def test_rejects_reproduction_mismatch():
    rows = load_results()

    target = next(
        row for row in rows
        if row["model"] == "Random Forest"
        and row["feature_set"] == "original_7"
    )

    target["average_precision"] += 0.01

    with pytest.raises(ValueError, match="Reproduction mismatch"):
        ablation.verify_existing_comparison(rows)


def test_rejects_missing_previous_comparison(tmp_path, monkeypatch):
    monkeypatch.setattr(
        ablation,
        "COMPARISON_PATH",
        tmp_path / "missing.csv",
    )

    with pytest.raises(FileNotFoundError):
        ablation.verify_existing_comparison(load_results())


def test_saves_aggregate_csv_only(tmp_path, monkeypatch):
    output = tmp_path / "ablation.csv"

    results = load_results()

    monkeypatch.setattr(ablation, "OUTPUT_PATH", output)

    ablation.save_results(results)

    assert output.is_file()
    assert b"\r" not in output.read_bytes()

    with output.open(
        newline="", encoding="utf-8"
    ) as handle:
        saved = list(csv.DictReader(handle))

    assert len(saved) == 10
    assert list(saved[0]) == ablation.FIELDNAMES

    assert "Customer ID" not in saved[0]
    assert "ObservationDate" not in saved[0]


def test_refuses_to_overwrite_existing_results(
    tmp_path, monkeypatch
):
    output = tmp_path / "ablation.csv"
    output.write_text("already exists", encoding="utf-8")

    monkeypatch.setattr(ablation, "OUTPUT_PATH", output)

    with pytest.raises(FileExistsError, match="overwrite"):
        ablation.save_results(load_results())
