"""Leakage-safe chronological stacking for BuyerPulse.

Base models:
- Logistic Regression
- Random Forest
- XGBoost

Meta-model:
- Logistic Regression

Out-of-fold predictions are generated using forward-chaining
monthly folds and a 60-day target-label maturity gap.

Embargo, validation, and test observations never enter fitting.
"""

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression

from src.evaluate import evaluate_binary_classifier
from src.model import (
    FEATURE_COLUMNS,
    RANDOM_STATE,
    build_logistic_regression_pipeline,
    build_random_forest_pipeline,
)
from src.train import _prepare_training_data
from src.xgboost_model import build_xgboost_pipeline


HORIZON_DAYS = 60
MIN_HISTORY_MONTHS = 3

BASE_MODEL_NAMES = (
    "logistic_regression",
    "random_forest",
    "xgboost",
)


def _build_base_models():
    """Return fresh, unfitted base-model pipelines."""
    return {
        "logistic_regression":
            build_logistic_regression_pipeline(),
        "random_forest":
            build_random_forest_pipeline(),
        "xgboost":
            build_xgboost_pipeline(),
    }


class ChronologicalStackingClassifier:
    """Stacking classifier with temporally valid OOF training."""

    def __init__(self, horizon_days=HORIZON_DAYS):
        if (
            isinstance(horizon_days, bool)
            or not isinstance(horizon_days, int)
            or horizon_days < 1
        ):
            raise ValueError(
                "horizon_days must be a positive integer."
            )

        self.horizon_days = horizon_days
        self.classes_ = None
        self.base_models_ = None
        self.meta_model_ = None
        self.fold_summary_ = None
        self.oof_samples_ = None

    def fit(self, X, y, observation_dates):
        """Fit meta-model on chronological OOF predictions."""

        X = pd.DataFrame(
            X,
            columns=FEATURE_COLUMNS,
        ).copy()

        y = pd.Series(y).reset_index(drop=True)

        dates = pd.to_datetime(
            pd.Series(observation_dates),
            errors="raise",
        ).reset_index(drop=True)

        if not (
            len(X) == len(y) == len(dates)
        ):
            raise ValueError(
                "Features, labels, and dates must align."
            )

        if dates.isna().any():
            raise ValueError(
                "Observation dates cannot be missing."
            )

        if not y.isin([0, 1]).all():
            raise ValueError(
                "Stacking requires binary targets."
            )

        if y.nunique() != 2:
            raise ValueError(
                "Training requires both target classes."
            )

        if not np.isfinite(
            X.to_numpy(dtype=float)
        ).all():
            raise ValueError(
                "Features must be finite."
            )

        unique_dates = sorted(dates.unique())

        if len(unique_dates) <= MIN_HISTORY_MONTHS:
            raise ValueError(
                "Insufficient monthly snapshots for stacking."
            )

        horizon = pd.Timedelta(days=self.horizon_days)

        oof_features = []
        oof_targets = []
        fold_summary = []

        for prediction_date in unique_dates[
            MIN_HISTORY_MONTHS:
        ]:
            cutoff = pd.Timestamp(prediction_date)

            eligible = (
                dates + horizon <= cutoff
            ).to_numpy()

            holdout = (
                dates == cutoff
            ).to_numpy()

            if not eligible.any() or not holdout.any():
                raise ValueError(
                    "Empty chronological stacking fold."
                )

            history_dates = dates.loc[eligible]

            if history_dates.max() + horizon > cutoff:
                raise ValueError(
                    "Training labels have not matured."
                )

            y_history = y.loc[eligible]

            if y_history.nunique() != 2:
                raise ValueError(
                    "Fold training requires both classes."
                )

            X_history = X.loc[eligible]
            X_holdout = X.loc[holdout]

            fold_predictions = []

            for name, model in _build_base_models().items():
                model.fit(
                    X_history,
                    y_history,
                )

                positive_index = list(
                    model.classes_
                ).index(1)

                probabilities = model.predict_proba(
                    X_holdout
                )[:, positive_index]

                fold_predictions.append(
                    probabilities
                )

            fold_matrix = np.column_stack(
                fold_predictions
            )

            oof_features.append(fold_matrix)
            oof_targets.append(
                y.loc[holdout].to_numpy()
            )

            fold_summary.append({
                "prediction_date": cutoff.date().isoformat(),
                "latest_training_date":
                    history_dates.max().date().isoformat(),
                "training_samples": int(eligible.sum()),
                "oof_samples": int(holdout.sum()),
            })

        meta_X = np.vstack(oof_features)
        meta_y = np.concatenate(oof_targets)

        if np.unique(meta_y).size != 2:
            raise ValueError(
                "Meta-training requires both classes."
            )

        meta_model = LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE,
        )

        meta_model.fit(meta_X, meta_y)

        # Refit all base models on the complete original
        # training partition, never on validation/test.
        final_models = _build_base_models()

        for model in final_models.values():
            model.fit(X, y)

        self.base_models_ = final_models
        self.meta_model_ = meta_model
        self.classes_ = meta_model.classes_
        self.fold_summary_ = fold_summary
        self.oof_samples_ = len(meta_y)

        return self

    def predict_proba(self, X):
        """Generate stacked class probabilities."""

        if self.meta_model_ is None:
            raise ValueError(
                "Stacking model has not been fitted."
            )

        X = pd.DataFrame(
            X,
            columns=FEATURE_COLUMNS,
        )

        predictions = []

        for name in BASE_MODEL_NAMES:
            model = self.base_models_[name]

            positive_index = list(
                model.classes_
            ).index(1)

            probabilities = model.predict_proba(
                X
            )[:, positive_index]

            predictions.append(probabilities)

        meta_X = np.column_stack(predictions)

        return self.meta_model_.predict_proba(
            meta_X
        )

    def predict(self, X):
        """Predict binary labels using threshold 0.5."""
        return (
            self.predict_proba(X)[:, 1] >= 0.5
        ).astype(int)


def train_stacking(dataset):
    """Fit chronological stacking and evaluate validation only."""

    (
        X_train,
        y_train,
        X_validation,
        y_validation,
    ) = _prepare_training_data(dataset)

    train = dataset.loc[
        dataset["partition"].eq("train")
    ]

    validation = dataset.loc[
        dataset["partition"].eq("validation")
    ]

    training_dates = pd.to_datetime(
        train["ObservationDate"]
    )

    validation_dates = pd.to_datetime(
        validation["ObservationDate"]
    )

    if (
        training_dates.max()
        + pd.Timedelta(days=HORIZON_DAYS)
        > validation_dates.min()
    ):
        raise ValueError(
            "Training labels have not matured before validation."
        )

    model = ChronologicalStackingClassifier(
        horizon_days=HORIZON_DAYS
    )

    model.fit(
        X_train,
        y_train,
        training_dates,
    )

    positive_index = list(
        model.classes_
    ).index(1)

    scores = model.predict_proba(
        X_validation
    )[:, positive_index]

    metrics = evaluate_binary_classifier(
        y_true=y_validation,
        y_score=scores,
        threshold=0.5,
    )

    return model, metrics
