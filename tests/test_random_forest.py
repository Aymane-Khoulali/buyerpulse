
"""Tests for BuyerPulse's Random Forest model."""

import numpy as np
import pandas as pd
import pytest

from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import NotFittedError

from src.model import (
    FEATURE_COLUMNS,
    RANDOM_STATE,
    build_random_forest_pipeline,
)
from src.train import train_random_forest


def make_dataset():
    """Build chronological synthetic customer snapshots."""
    rows = []

    for index in range(60):
        if index < 40:
            partition = "train"
            date = "2010-12-01"
        elif index < 50:
            partition = "validation"
            date = "2011-04-01"
        elif index < 55:
            partition = "embargo"
            date = "2011-06-01"
        else:
            partition = "test"
            date = "2011-09-01"

        rows.append(
            {
                "Customer ID": 1000 + index,
                "ObservationDate": date,
                "partition": partition,
                "recency_days": float((index * 7) % 90),
                "frequency": float(1 + index % 12),
                "monetary": float(100 + index * 23),
                "average_order_value": float(
                    20 + index % 30
                ),
                "avg_days_between_orders": float(
                    5 + index % 25
                ),
                "purchase_frequency_30d": float(
                    index % 6
                ),
                "unique_products": float(
                    1 + index % 9
                ),
                "repeat_purchase_60d": index % 2,
            }
        )

    return pd.DataFrame(rows)


def test_random_forest_factory_is_unfitted():
    model = build_random_forest_pipeline()

    forest = model.named_steps["classifier"]

    assert isinstance(forest, RandomForestClassifier)
    assert forest.n_estimators == 200
    assert forest.max_depth == 8
    assert forest.min_samples_leaf == 20
    assert forest.max_features == "sqrt"
    assert forest.bootstrap is True
    assert forest.random_state == RANDOM_STATE

    with pytest.raises(NotFittedError):
        model.predict_proba(
            np.zeros((2, len(FEATURE_COLUMNS)))
        )


@pytest.mark.parametrize(
    "parameter,invalid_value",
    [
        ("n_estimators", 0),
        ("n_estimators", -1),
        ("n_estimators", 1.5),
        ("n_estimators", True),
        ("max_depth", 0),
        ("max_depth", -2),
        ("max_depth", False),
        ("min_samples_leaf", 0),
        ("min_samples_leaf", -1),
        ("min_samples_leaf", True),
    ],
)
def test_random_forest_rejects_invalid_parameters(
    parameter,
    invalid_value,
):
    with pytest.raises(ValueError, match=parameter):
        build_random_forest_pipeline(
            **{parameter: invalid_value}
        )


def test_random_forest_trains_and_evaluates():
    dataset = make_dataset()

    model, metrics = train_random_forest(
        dataset,
        n_estimators=10,
        max_depth=4,
        min_samples_leaf=2,
    )

    assert model.named_steps["classifier"].bootstrap is True
    assert len(model.classes_) == 2
    assert metrics["samples"] == 10
    assert 0 <= metrics["average_precision"] <= 1
    assert 0 <= metrics["roc_auc"] <= 1


def test_random_forest_excludes_embargo_and_test():
    dataset = make_dataset()

    model_a, metrics_a = train_random_forest(
        dataset,
        n_estimators=10,
        max_depth=4,
        min_samples_leaf=2,
    )

    modified = dataset.copy()

    excluded = modified["partition"].isin(
        ["embargo", "test"]
    )

    modified.loc[
        excluded,
        list(FEATURE_COLUMNS),
    ] = 999999.0

    modified.loc[
        excluded,
        "repeat_purchase_60d",
    ] = 1

    model_b, metrics_b = train_random_forest(
        modified,
        n_estimators=10,
        max_depth=4,
        min_samples_leaf=2,
    )

    assert metrics_a == metrics_b

    validation = dataset.loc[
        dataset["partition"].eq("validation"),
        list(FEATURE_COLUMNS),
    ]

    np.testing.assert_allclose(
        model_a.predict_proba(validation),
        model_b.predict_proba(validation),
    )


def test_random_forest_is_reproducible():
    dataset = make_dataset()

    model_a, metrics_a = train_random_forest(
        dataset,
        n_estimators=10,
        max_depth=4,
        min_samples_leaf=2,
    )

    model_b, metrics_b = train_random_forest(
        dataset,
        n_estimators=10,
        max_depth=4,
        min_samples_leaf=2,
    )

    assert metrics_a == metrics_b

    validation = dataset.loc[
        dataset["partition"].eq("validation"),
        list(FEATURE_COLUMNS),
    ]

    np.testing.assert_allclose(
        model_a.predict_proba(validation),
        model_b.predict_proba(validation),
    )


def test_random_forest_exposes_feature_importances():
    dataset = make_dataset()

    model, _ = train_random_forest(
        dataset,
        n_estimators=10,
        max_depth=4,
        min_samples_leaf=2,
    )

    forest = model.named_steps["classifier"]

    importances = forest.feature_importances_

    assert len(importances) == len(FEATURE_COLUMNS)
    assert np.isfinite(importances).all()
    assert (importances >= 0).all()
    assert np.isclose(importances.sum(), 1.0)


def test_random_forest_rejects_missing_features():
    dataset = make_dataset().drop(columns=["monetary"])

    with pytest.raises(
        ValueError,
        match="Missing dataset columns",
    ):
        train_random_forest(
            dataset,
            n_estimators=10,
        )


def test_random_forest_rejects_date_overlap():
    dataset = make_dataset()

    dataset.loc[
        dataset["partition"].eq("validation"),
        "ObservationDate",
    ] = "2010-12-01"

    with pytest.raises(ValueError, match="overlap"):
        train_random_forest(
            dataset,
            n_estimators=10,
        )


def test_random_forest_rejects_nonfinite_features():
    dataset = make_dataset()

    dataset.loc[0, "monetary"] = np.inf

    with pytest.raises(
        ValueError,
        match="non-finite",
    ):
        train_random_forest(
            dataset,
            n_estimators=10,
        )
