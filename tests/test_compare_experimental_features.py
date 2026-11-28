"""Tests for controlled BuyerPulse feature-set comparisons."""

import csv

import numpy as np
import pandas as pd
import pytest

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from scripts import compare_experimental_features as comparison


def make_small_data():
    features = comparison.EXPANDED_FEATURES

    train = pd.DataFrame({
        feature: np.arange(1, 13, dtype=float) + index
        for index, feature in enumerate(features)
    })

    validation = pd.DataFrame({
        feature: np.arange(13, 19, dtype=float) + index
        for index, feature in enumerate(features)
    })

    train["Customer ID"] = range(1, 13)
    validation["Customer ID"] = range(13, 19)

    train["ObservationDate"] = pd.Timestamp("2011-01-01")
    validation["ObservationDate"] = pd.Timestamp("2011-04-01")

    train["repeat_purchase_60d"] = [0, 1] * 6
    validation["repeat_purchase_60d"] = [0, 1] * 3

    train["partition"] = "train"
    validation["partition"] = "validation"

    return train, validation


def make_valid_results():
    results = []

    for model_name in comparison.MODEL_FACTORIES:
        for feature_set, count in [
            ("original_7", 7),
            ("experimental_10", 10),
        ]:
            row = {
                "model": model_name,
                "feature_set": feature_set,
                "feature_count": count,
                "evaluation_partition": "validation",
                "training_snapshots": 32873,
                "validation_snapshots": 9538,
                "classification_threshold": 0.5,
                "random_state": 42,
                "average_precision": 0.65,
                "roc_auc": 0.79,
                "precision": 0.70,
                "recall": 0.40,
                "f1": 0.51,
                "tn": 6500,
                "fp": 323,
                "fn": 1629,
                "tp": 1086,
            }

            results.append(row)

    return results


def test_feature_sets_are_nested():
    assert len(comparison.ORIGINAL_FEATURES) == 7
    assert len(comparison.EXPANDED_FEATURES) == 10

    assert (
        comparison.EXPANDED_FEATURES[:7]
        == comparison.ORIGINAL_FEATURES
    )

    assert len(set(comparison.EXPANDED_FEATURES)) == 10


def test_real_dataset_is_validation_only():
    train, validation = comparison.load_development_data()

    assert len(train) == 32873
    assert len(validation) == 9538

    assert train["partition"].eq("train").all()
    assert validation["partition"].eq("validation").all()


def test_real_dataset_has_mature_training_labels():
    train, validation = comparison.load_development_data()

    assert (
        train["ObservationDate"].max()
        + pd.Timedelta(days=60)
        <= validation["ObservationDate"].min()
    )


def test_rejects_validation_data_in_training():
    train, validation = make_small_data()

    train.loc[0, "partition"] = "validation"

    with pytest.raises(ValueError, match="training partition"):
        comparison.run_comparison(train, validation)


def test_rejects_training_data_in_validation():
    train, validation = make_small_data()

    validation.loc[0, "partition"] = "train"

    with pytest.raises(ValueError, match="validation partition"):
        comparison.run_comparison(train, validation)


def test_rejects_missing_target_class():
    train, validation = make_small_data()

    train["repeat_purchase_60d"] = 0

    with pytest.raises(ValueError, match="both classes"):
        comparison.run_comparison(train, validation)


def test_four_matched_comparisons_with_synthetic_data(monkeypatch):
    train, validation = make_small_data()

    monkeypatch.setattr(
        comparison,
        "MODEL_FACTORIES",
        {
            "Logistic Regression": lambda: make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=200),
            ),
            "Random Forest": lambda: DecisionTreeClassifier(
                max_depth=2,
                random_state=42,
            ),
        },
    )

    results = comparison.run_comparison(train, validation)

    assert len(results) == 4

    assert {
        (row["model"], row["feature_set"])
        for row in results
    } == {
        ("Logistic Regression", "original_7"),
        ("Logistic Regression", "experimental_10"),
        ("Random Forest", "original_7"),
        ("Random Forest", "experimental_10"),
    }

    assert all(
        row["evaluation_partition"] == "validation"
        for row in results
    )

    assert all(
        row["validation_snapshots"] == 6
        for row in results
    )


def test_valid_results_pass_validation():
    comparison.validate_results(make_valid_results())


def test_rejects_missing_model_result():
    results = make_valid_results()[:-1]

    with pytest.raises(ValueError, match="four"):
        comparison.validate_results(results)


def test_rejects_duplicate_model_configuration():
    results = make_valid_results()

    results[1] = results[0].copy()

    with pytest.raises(ValueError, match="Missing or duplicate"):
        comparison.validate_results(results)


def test_rejects_non_validation_result():
    results = make_valid_results()
    results[0]["evaluation_partition"] = "test"

    with pytest.raises(ValueError, match="Non-validation"):
        comparison.validate_results(results)


def test_rejects_invalid_confusion_matrix():
    results = make_valid_results()
    results[0]["fn"] += 1

    with pytest.raises(ValueError, match="confusion matrix"):
        comparison.validate_results(results)


def test_rejects_invalid_ap():
    results = make_valid_results()
    results[0]["average_precision"] = np.nan

    with pytest.raises(ValueError, match="average_precision"):
        comparison.validate_results(results)


def test_rejects_invalid_sample_count():
    results = make_valid_results()
    results[0]["training_snapshots"] = 100

    with pytest.raises(ValueError, match="Training count"):
        comparison.validate_results(results)


def test_saves_only_aggregate_results(tmp_path, monkeypatch):
    path = tmp_path / "comparison.csv"

    monkeypatch.setattr(comparison, "OUTPUT_PATH", path)

    comparison.save_results(make_valid_results())

    assert path.is_file()
    assert b"\r" not in path.read_bytes()

    with path.open(
        encoding="utf-8", newline=""
    ) as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 4
    assert list(rows[0]) == comparison.FIELDNAMES

    assert "Customer ID" not in rows[0]
    assert "ObservationDate" not in rows[0]


def test_refuses_to_overwrite_results(tmp_path, monkeypatch):
    path = tmp_path / "comparison.csv"
    path.write_text("already exists", encoding="utf-8")

    monkeypatch.setattr(comparison, "OUTPUT_PATH", path)

    with pytest.raises(FileExistsError, match="overwrite"):
        comparison.save_results(make_valid_results())


def test_real_comparison_table_has_four_rows():
    with comparison.OUTPUT_PATH.open(
        newline="", encoding="utf-8"
    ) as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 4

    assert {
        row["feature_set"]
        for row in rows
    } == {"original_7", "experimental_10"}

    assert all(
        row["evaluation_partition"] == "validation"
        for row in rows
    )
