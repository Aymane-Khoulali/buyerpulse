
"""Tests for leakage-safe chronological BuyerPulse stacking."""

import numpy as np
import pandas as pd
import pytest

from src.model import (
    FEATURE_COLUMNS,
    build_logistic_regression_pipeline,
    build_random_forest_pipeline,
)
from src.stacking import (
    BASE_MODEL_NAMES,
    ChronologicalStackingClassifier,
    train_stacking,
)
from src.xgboost_model import build_xgboost_pipeline


def make_stacking_dataset():
    """Create chronological monthly customer snapshots."""
    rows = []
    customer_id = 1000

    training_dates = pd.date_range(
        "2010-04-01",
        "2010-10-01",
        freq="MS",
    )

    schedule = [
        ("train", date, 12)
        for date in training_dates
    ]

    schedule.extend([
        ("embargo", pd.Timestamp("2011-02-01"), 6),
        ("validation", pd.Timestamp("2011-04-01"), 10),
        ("embargo", pd.Timestamp("2011-06-01"), 6),
        ("test", pd.Timestamp("2011-08-01"), 6),
    ])

    for month_index, (partition, date, count) in enumerate(
        schedule
    ):
        for index in range(count):
            positive = (index + month_index) % 2

            rows.append({
                "Customer ID": customer_id,
                "ObservationDate": date,
                "partition": partition,
                "recency_days": float(
                    5 + (index * 7 + month_index) % 90
                ),
                "frequency": float(1 + index % 9),
                "monetary": float(
                    100 + index * 23 + month_index * 11
                ),
                "average_order_value": float(
                    30 + index * 5
                ),
                "avg_days_between_orders": float(
                    3 + index % 12
                ),
                "purchase_frequency_30d": float(
                    index % 5
                ),
                "unique_products": float(
                    1 + index % 7
                ),
                "repeat_purchase_60d": positive,
            })

            customer_id += 1

    return pd.DataFrame(rows)


@pytest.fixture
def fast_base_models(monkeypatch):
    """Use smaller base estimators for fast automated tests."""
    import src.stacking as stacking_module

    def build_small_models():
        return {
            "logistic_regression":
                build_logistic_regression_pipeline(),
            "random_forest":
                build_random_forest_pipeline(
                    n_estimators=8,
                    max_depth=4,
                    min_samples_leaf=2,
                ),
            "xgboost":
                build_xgboost_pipeline(
                    n_estimators=8,
                    max_depth=2,
                    learning_rate=0.1,
                    min_child_weight=1.0,
                    subsample=1.0,
                    colsample_bytree=1.0,
                ),
        }

    monkeypatch.setattr(
        stacking_module,
        "_build_base_models",
        build_small_models,
    )


def fit_training_partition(dataset):
    """Fit chronological stacking using train observations."""
    train = dataset.loc[
        dataset["partition"].eq("train")
    ]

    model = ChronologicalStackingClassifier()

    model.fit(
        train.loc[:, list(FEATURE_COLUMNS)],
        train["repeat_purchase_60d"],
        train["ObservationDate"],
    )

    return model


def validation_features(dataset):
    """Extract validation features without test observations."""
    return dataset.loc[
        dataset["partition"].eq("validation"),
        list(FEATURE_COLUMNS),
    ]


def test_stacking_configuration():
    model = ChronologicalStackingClassifier()

    assert model.horizon_days == 60
    assert model.meta_model_ is None
    assert model.base_models_ is None
    assert len(BASE_MODEL_NAMES) == 3
    assert set(BASE_MODEL_NAMES) == {
        "logistic_regression",
        "random_forest",
        "xgboost",
    }


@pytest.mark.parametrize(
    "invalid_horizon",
    [0, -1, 1.5, True, False, "60"],
)
def test_stacking_rejects_invalid_horizon(invalid_horizon):
    with pytest.raises(
        ValueError,
        match="horizon_days",
    ):
        ChronologicalStackingClassifier(
            horizon_days=invalid_horizon
        )


def test_stacking_rejects_unfitted_prediction():
    model = ChronologicalStackingClassifier()

    X = pd.DataFrame(
        np.zeros((2, len(FEATURE_COLUMNS))),
        columns=FEATURE_COLUMNS,
    )

    with pytest.raises(
        ValueError,
        match="not been fitted",
    ):
        model.predict_proba(X)


def test_stacking_trains_and_evaluates(fast_base_models):
    dataset = make_stacking_dataset()

    model, metrics = train_stacking(dataset)

    assert len(model.classes_) == 2
    assert len(model.base_models_) == 3
    assert model.meta_model_ is not None

    assert metrics["samples"] == 10
    assert 0 <= metrics["average_precision"] <= 1
    assert 0 <= metrics["roc_auc"] <= 1

    assert sum(
        metrics[name]
        for name in ("tn", "fp", "fn", "tp")
    ) == 10


def test_stacking_fold_boundaries(fast_base_models):
    dataset = make_stacking_dataset()

    model = fit_training_partition(dataset)

    folds = model.fold_summary_

    assert len(folds) == 4

    expected_dates = [
        "2010-07-01",
        "2010-08-01",
        "2010-09-01",
        "2010-10-01",
    ]

    assert [
        fold["prediction_date"]
        for fold in folds
    ] == expected_dates

    for fold in folds:
        prediction_date = pd.Timestamp(
            fold["prediction_date"]
        )

        latest_training_date = pd.Timestamp(
            fold["latest_training_date"]
        )

        assert (
            latest_training_date
            + pd.Timedelta(days=60)
            <= prediction_date
        )

        assert fold["training_samples"] > 0
        assert fold["oof_samples"] == 12


def test_stacking_oof_sample_count(fast_base_models):
    dataset = make_stacking_dataset()

    model = fit_training_partition(dataset)

    assert model.oof_samples_ == 48
    assert sum(
        fold["oof_samples"]
        for fold in model.fold_summary_
    ) == 48


def test_stacking_probabilities_are_valid(fast_base_models):
    dataset = make_stacking_dataset()

    model, _ = train_stacking(dataset)

    scores = model.predict_proba(
        validation_features(dataset)
    )

    assert scores.shape == (10, 2)
    assert np.isfinite(scores).all()
    assert (scores >= 0).all()
    assert (scores <= 1).all()

    np.testing.assert_allclose(
        scores.sum(axis=1),
        1.0,
        atol=1e-6,
    )


def test_stacking_binary_predictions(fast_base_models):
    dataset = make_stacking_dataset()

    model, _ = train_stacking(dataset)

    predictions = model.predict(
        validation_features(dataset)
    )

    assert len(predictions) == 10
    assert set(np.unique(predictions)).issubset({0, 1})


def test_stacking_excludes_embargo_and_test(
    fast_base_models,
):
    dataset = make_stacking_dataset()

    model_a, metrics_a = train_stacking(dataset)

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

    model_b, metrics_b = train_stacking(modified)

    assert metrics_a == metrics_b

    np.testing.assert_allclose(
        model_a.predict_proba(
            validation_features(dataset)
        ),
        model_b.predict_proba(
            validation_features(dataset)
        ),
        atol=1e-6,
    )


def test_stacking_is_reproducible(fast_base_models):
    dataset = make_stacking_dataset()

    model_a, metrics_a = train_stacking(dataset)
    model_b, metrics_b = train_stacking(dataset)

    assert metrics_a == metrics_b
    assert model_a.fold_summary_ == model_b.fold_summary_

    np.testing.assert_allclose(
        model_a.predict_proba(
            validation_features(dataset)
        ),
        model_b.predict_proba(
            validation_features(dataset)
        ),
        atol=1e-6,
    )


def test_stacking_rejects_missing_features(
    fast_base_models,
):
    dataset = make_stacking_dataset().drop(
        columns=["monetary"]
    )

    with pytest.raises(
        ValueError,
        match="Missing dataset columns",
    ):
        train_stacking(dataset)


def test_stacking_rejects_nonfinite_features(
    fast_base_models,
):
    dataset = make_stacking_dataset()

    index = dataset.index[
        dataset["partition"].eq("train")
    ][0]

    dataset.loc[index, "monetary"] = np.inf

    with pytest.raises(
        ValueError,
        match="non-finite",
    ):
        train_stacking(dataset)


def test_stacking_rejects_invalid_targets(
    fast_base_models,
):
    dataset = make_stacking_dataset()

    index = dataset.index[
        dataset["partition"].eq("train")
    ][0]

    dataset.loc[
        index,
        "repeat_purchase_60d",
    ] = 2

    with pytest.raises(
        ValueError,
        match="binary targets",
    ):
        train_stacking(dataset)


def test_stacking_rejects_insufficient_months(
    fast_base_models,
):
    dataset = make_stacking_dataset()

    train = dataset.loc[
        dataset["partition"].eq("train")
    ]

    first_three = sorted(
        pd.to_datetime(
            train["ObservationDate"]
        ).unique()
    )[:3]

    short_train = train.loc[
        pd.to_datetime(
            train["ObservationDate"]
        ).isin(first_three)
    ]

    model = ChronologicalStackingClassifier()

    with pytest.raises(
        ValueError,
        match="Insufficient monthly snapshots",
    ):
        model.fit(
            short_train.loc[:, list(FEATURE_COLUMNS)],
            short_train["repeat_purchase_60d"],
            short_train["ObservationDate"],
        )


def test_stacking_rejects_unmatured_validation_labels(
    fast_base_models,
):
    dataset = make_stacking_dataset()

    dataset.loc[
        dataset["partition"].eq("validation"),
        "ObservationDate",
    ] = "2010-11-01"

    with pytest.raises(
        ValueError,
        match="not matured",
    ):
        train_stacking(dataset)


def test_stacking_rejects_date_overlap(
    fast_base_models,
):
    dataset = make_stacking_dataset()

    dataset.loc[
        dataset["partition"].eq("validation"),
        "ObservationDate",
    ] = "2010-10-01"

    with pytest.raises(
        ValueError,
        match="overlap",
    ):
        train_stacking(dataset)


def test_stacking_final_models_use_all_training_rows(
    fast_base_models,
):
    dataset = make_stacking_dataset()

    model = fit_training_partition(dataset)

    assert len(model.base_models_) == 3
    assert model.oof_samples_ == 48

    train_rows = dataset["partition"].eq("train").sum()

    assert train_rows == 84

    for base_model in model.base_models_.values():
        assert hasattr(base_model, "classes_")
        assert list(base_model.classes_) == [0, 1]


def test_stacking_meta_model_has_three_inputs(
    fast_base_models,
):
    dataset = make_stacking_dataset()

    model = fit_training_partition(dataset)

    assert model.meta_model_.coef_.shape == (1, 3)
    assert model.meta_model_.intercept_.shape == (1,)
