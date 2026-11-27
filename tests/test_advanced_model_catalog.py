"""Tests for the BuyerPulse advanced-model experiment catalog."""

import json

import pytest

from scripts import build_advanced_model_catalog as catalog


def make_report(
    *,
    ap="0.65",
    tp="1000",
    configuration=True,
    stacking=False,
):
    """Build a synthetic Markdown report with seven validation metrics."""

    if stacking:
        config_section = """
## 3. Ensemble Architecture

Base models:
- Logistic Regression
- Random Forest
- XGBoost

Meta-model:
- max_iter=2000
- random_state=42

## 4. Leakage-Safe Chronological Methodology

Seven forward-chaining folds generate OOF predictions.
"""
    elif configuration:
        config_section = """
## 3. Model Configuration

| Parameter | Value |
|---|---|
| n_estimators | 200 |
| max_depth | 8 |
"""
    else:
        config_section = """
## 3. Model Configuration

Configuration details unavailable.
"""

    return f"""
# Synthetic experiment

{config_section}

## 5. Validation Results

| Metric | Model |
|---|---:|
| Average Precision | {ap} |
| ROC-AUC | 0.80 |
| Precision | 0.70 |
| Recall | 0.40 |
| F1 | 0.50 |
| True negatives | 6,000 |
| False positives | 500 |
| False negatives | 2,038 |
| True positives | {tp} |

## 6. Comparison

This section must not be parsed as validation results.
"""


def write_report(tmp_path, content):
    path = tmp_path / "experiment.md"
    path.write_text(content, encoding="utf-8")
    return path


def test_parses_valid_baseline_report(tmp_path):
    path = write_report(tmp_path, make_report())

    record = catalog.parse_report("Random Forest", path)

    assert record["model"] == "Random Forest"
    assert record["experiment_type"] == "baseline"
    assert record["evaluation_partition"] == "validation"
    assert record["average_precision"] == pytest.approx(0.65)
    assert record["roc_auc"] == pytest.approx(0.80)
    assert record["fn"] == 2038

    configuration = json.loads(record["configuration_json"])
    assert configuration["n_estimators"] == "200"
    assert configuration["max_depth"] == "8"


def test_parses_stacking_architecture(tmp_path):
    path = write_report(
        tmp_path,
        make_report(stacking=True),
    )

    record = catalog.parse_report(
        "Chronological Stacking",
        path,
    )

    configuration = json.loads(record["configuration_json"])

    assert len(configuration["base_models"]) == 3
    assert configuration["meta_classifier"] == "LogisticRegression"
    assert configuration["forward_chaining_folds"] == 7
    assert configuration["label_horizon_days"] == 60


def test_rejects_missing_validation_section(tmp_path):
    path = write_report(
        tmp_path,
        "## 3. Model Configuration\nNothing else.",
    )

    with pytest.raises(ValueError, match="Validation Results"):
        catalog.parse_report("Random Forest", path)


@pytest.mark.parametrize(
    "invalid_ap",
    ["not-a-number", "-0.1", "1.5", "nan", "inf"],
)
def test_rejects_invalid_average_precision(tmp_path, invalid_ap):
    path = write_report(
        tmp_path,
        make_report(ap=invalid_ap),
    )

    with pytest.raises(ValueError):
        catalog.parse_report("Random Forest", path)


def test_rejects_inconsistent_confusion_matrix(tmp_path):
    path = write_report(
        tmp_path,
        make_report(tp="999"),
    )

    with pytest.raises(ValueError, match="confusion matrix"):
        catalog.parse_report("Random Forest", path)


def test_rejects_missing_configuration_table(tmp_path):
    path = write_report(
        tmp_path,
        make_report(configuration=False),
    )

    with pytest.raises(ValueError, match="configuration table"):
        catalog.parse_report("Random Forest", path)


def test_rejects_missing_stacking_folds(tmp_path):
    report = make_report(stacking=True).replace(
        "Seven forward-chaining folds",
        "Unspecified folds",
    )
    path = write_report(tmp_path, report)

    with pytest.raises(ValueError, match="folds"):
        catalog.parse_report("Chronological Stacking", path)


def test_real_reports_cover_all_seven_models():
    records = catalog.build_catalog()

    assert len(records) == 7
    assert {row["model"] for row in records} == set(
        catalog.EXPERIMENTS
    )
    assert all(
        row["evaluation_partition"] == "validation"
        for row in records
    )
    assert all(
        json.loads(row["configuration_json"])
        for row in records
    )


def test_real_stacking_is_validation_ap_leader():
    records = catalog.build_catalog()
    leader = max(
        records,
        key=lambda row: row["average_precision"],
    )

    assert leader["model"] == "Chronological Stacking"
    assert leader["average_precision"] == pytest.approx(
        0.667131
    )


def test_real_adaboost_has_highest_f1():
    records = catalog.build_catalog()
    leader = max(records, key=lambda row: row["f1"])

    assert leader["model"] == "AdaBoost"
    assert leader["f1"] == pytest.approx(0.589266)
