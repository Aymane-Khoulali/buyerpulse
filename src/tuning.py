
"""Controlled chronological hyperparameter tuning for BuyerPulse.

All candidate models are fitted on training data only.
Model selection uses validation Average Precision.
Held-out test and embargo observations are excluded.
"""

from itertools import product

import numpy as np
import pandas as pd
from sklearn.base import clone

from src.evaluate import evaluate_binary_classifier
from src.model import (
    build_decision_tree_pipeline,
    build_knn_pipeline,
    build_logistic_regression_pipeline,
)
from src.train import _prepare_training_data


# Fixed candidate grids established before experimentation.
TUNING_GRID = {
    "logistic_regression": [
        {"classifier__C": c}
        for c in (0.1, 1.0, 10.0)
    ],
    "knn": [
        {
            "classifier__n_neighbors": k,
            "classifier__weights": weights,
        }
        for k, weights in product(
            (5, 15, 31),
            ("uniform", "distance"),
        )
    ],
    "decision_tree": [
        {
            "classifier__max_depth": depth,
            "classifier__min_samples_leaf": leaf,
        }
        for depth, leaf in product(
            (3, 5, 7),
            (20, 50),
        )
    ],
}


MODEL_FACTORIES = {
    "logistic_regression": build_logistic_regression_pipeline,
    "knn": build_knn_pipeline,
    "decision_tree": build_decision_tree_pipeline,
}


def run_tuning(dataset: pd.DataFrame) -> pd.DataFrame:
    """Evaluate fixed candidates on chronological validation data.

    Returns an aggregate results table, sorted by descending
    Average Precision. No customer identifiers or individual
    prediction scores are returned.
    """
    (
        X_train,
        y_train,
        X_validation,
        y_validation,
    ) = _prepare_training_data(dataset)

    results = []

    for model_name, configurations in TUNING_GRID.items():
        base_model = MODEL_FACTORIES[model_name]()

        for candidate_number, parameters in enumerate(
            configurations,
            start=1,
        ):
            model = clone(base_model)
            model.set_params(**parameters)

            model.fit(X_train, y_train)

            positive_index = list(model.classes_).index(1)

            scores = model.predict_proba(
                X_validation
            )[:, positive_index]

            metrics = evaluate_binary_classifier(
                y_true=y_validation,
                y_score=scores,
                threshold=0.5,
            )

            results.append(
                {
                    "model": model_name,
                    "candidate": candidate_number,
                    "parameters": str(parameters),
                    "average_precision": metrics[
                        "average_precision"
                    ],
                    "roc_auc": metrics["roc_auc"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1": metrics["f1"],
                    "samples": metrics["samples"],
                }
            )

    if not results:
        raise ValueError("No tuning candidates were evaluated.")

    table = pd.DataFrame(results)

    if not np.isfinite(
        table["average_precision"].to_numpy()
    ).all():
        raise ValueError(
            "Tuning requires finite Average Precision values."
        )

    return (
        table.sort_values(
            ["average_precision", "roc_auc"],
            ascending=[False, False],
            kind="stable",
        )
        .reset_index(drop=True)
    )


def select_best_per_model(
    tuning_results: pd.DataFrame,
) -> pd.DataFrame:
    """Select the best validation candidate for each model."""
    required = {
        "model",
        "average_precision",
        "roc_auc",
    }

    missing = required - set(tuning_results.columns)

    if missing:
        raise ValueError(
            f"Missing tuning result columns: {sorted(missing)}"
        )

    if tuning_results.empty:
        raise ValueError("Tuning results cannot be empty.")

    ranked = tuning_results.sort_values(
        ["average_precision", "roc_auc"],
        ascending=[False, False],
        kind="stable",
    )

    return (
        ranked.drop_duplicates(subset=["model"])
        .reset_index(drop=True)
    )
