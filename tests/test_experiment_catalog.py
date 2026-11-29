"""Tests for the documented BuyerPulse experiment catalog."""

import pytest

from scripts.build_experiment_catalog import (
    FIELDNAMES,
    REPORT_PATH,
    parse_tuning_results,
)


START = "## 5. Complete Validation Results"
END = "## 6. Best Tuned Candidate Per Model"


def make_report(
    *,
    count=15,
    invalid_metric=None,
    duplicate=False,
):
    """Build a small synthetic tuning report."""
    rows = [
        "| Model | Configuration | AP | ROC-AUC | F1 |",
        "|---|---|---:|---:|---:|",
    ]

    for index in range(count):
        config = f"config={index}"

        if duplicate and index == count - 1:
            config = "config=0"

        ap = "0.65"

        if invalid_metric is not None and index == 0:
            ap = str(invalid_metric)

        rows.append(
            f"| Test Model | {config} | {ap} | 0.80 | 0.55 |"
        )

    return "\n".join([
        START,
        *rows,
        END,
    ])


def test_parses_fifteen_documented_configurations():
    records = parse_tuning_results(make_report())

    assert len(records) == 15
    assert all(
        row["evaluation_partition"] == "validation"
        for row in records
    )
    assert all(
        set(row) == set(FIELDNAMES)
        for row in records
    )


def test_preserves_numeric_metrics():
    records = parse_tuning_results(make_report())

    assert records[0]["average_precision"] == pytest.approx(0.65)
    assert records[0]["roc_auc"] == pytest.approx(0.80)
    assert records[0]["f1"] == pytest.approx(0.55)


def test_rejects_missing_sections():
    with pytest.raises(ValueError, match="sections"):
        parse_tuning_results("No documented tuning table")


def test_rejects_wrong_configuration_count():
    with pytest.raises(ValueError, match="Expected 15"):
        parse_tuning_results(make_report(count=14))


def test_rejects_duplicate_configurations():
    with pytest.raises(ValueError, match="Duplicate"):
        parse_tuning_results(make_report(duplicate=True))


@pytest.mark.parametrize(
    "invalid_value",
    ["not-a-number", -0.1, 1.5, "nan", "inf"],
)
def test_rejects_invalid_average_precision(invalid_value):
    with pytest.raises(ValueError):
        parse_tuning_results(
            make_report(invalid_metric=invalid_value)
        )


def test_real_documented_report_parses():
    """Verify that the existing report matches the expected schema."""
    report = REPORT_PATH.read_text(encoding="utf-8")
    records = parse_tuning_results(report)

    assert len(records) == 15

    best = max(
        records,
        key=lambda row: row["average_precision"],
    )

    assert best["model"] == "Logistic Regression"
    assert best["configuration"] == "C=10"
    assert best["average_precision"] == pytest.approx(0.646762)
