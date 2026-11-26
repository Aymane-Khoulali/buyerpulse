
"""Phase 9 paired bootstrap comparison of BuyerPulse finalists.

Compare:
- Chronological Stacking vs Random Forest
- Chronological Stacking vs XGBoost

Models train exclusively on the existing training partition.

Predictions are generated on validation observations only.

Customers are resampled as complete clusters to account for
repeated monthly snapshots.

Only aggregate statistics are printed.

No embargo or held-out test predictions are generated.

Run:
    python -m scripts.analyze_finalists_bootstrap
"""

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.analyze_temporal_robustness import (
    prepare_validation,
)
from src.bootstrap_comparison import (
    paired_cluster_bootstrap_ap,
)
from src.model import FEATURE_COLUMNS, TARGET_COLUMN
from src.stacking import train_stacking
from src.train import train_random_forest
from src.xgboost_model import train_xgboost


DATASET_PATH = Path(
    "data/processed/buyerpulse_training.csv"
)

BOOTSTRAP_ITERATIONS = 1000
CONFIDENCE_LEVEL = 0.95
RANDOM_STATE = 42

MODEL_TRAINERS = {
    "chronological_stacking": train_stacking,
    "random_forest": train_random_forest,
    "xgboost": train_xgboost,
}

COMPARISONS = (
    ("random_forest", "chronological_stacking"),
    ("xgboost", "chronological_stacking"),
)


def analyze_finalists_bootstrap(
    dataset: pd.DataFrame,
    n_iterations: int = BOOTSTRAP_ITERATIONS,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Return aggregate, validation-only bootstrap comparisons."""

    validation = prepare_validation(dataset)

    # prepare_validation selects and validates only the
    # designated April/May 2011 validation observations.
    X_validation = validation.loc[
        :,
        list(FEATURE_COLUMNS),
    ]

    y_validation = validation[
        TARGET_COLUMN
    ].to_numpy()

    customer_ids = validation[
        "Customer ID"
    ].to_numpy()

    model_scores = {}

    for name, trainer in MODEL_TRAINERS.items():
        print(f"Fitting finalist: {name}", flush=True)

        # Existing trainers fit on train only.
        # Their internal evaluation uses validation only.
        model, _ = trainer(dataset)

        positive_index = list(
            model.classes_
        ).index(1)

        scores = model.predict_proba(
            X_validation
        )[:, positive_index]

        if (
            len(scores) != len(validation)
            or not np.isfinite(scores).all()
        ):
            raise ValueError(
                f"{name}: invalid validation predictions."
            )

        model_scores[name] = scores

        print(
            f"Validation predictions completed: {name}",
            flush=True,
        )

    results = []

    for reference, candidate in COMPARISONS:
        print(
            f"Bootstrapping: {candidate} minus {reference}",
            flush=True,
        )

        comparison = paired_cluster_bootstrap_ap(
            customer_ids=customer_ids,
            y_true=y_validation,
            model_scores=model_scores,
            reference_model=reference,
            candidate_model=candidate,
            n_iterations=n_iterations,
            confidence_level=CONFIDENCE_LEVEL,
            random_state=random_state,
        )

        results.append(comparison)

    # Return only aggregate results, never raw predictions.
    return pd.DataFrame(results)


def main():
    """Run and print the validation bootstrap analysis."""

    dataset = pd.read_csv(DATASET_PATH)

    print(
        "\n=== BUYERPULSE PHASE 9: "
        "CUSTOMER-CLUSTERED BOOTSTRAP ==="
    )

    print("Evaluation partition: validation only")
    print("Comparison metric: Average Precision")
    print(
        f"Bootstrap repetitions: {BOOTSTRAP_ITERATIONS}"
    )
    print(f"Confidence level: {CONFIDENCE_LEVEL:.0%}")
    print(f"Random seed: {RANDOM_STATE}")

    results = analyze_finalists_bootstrap(
        dataset=dataset,
        n_iterations=BOOTSTRAP_ITERATIONS,
        random_state=RANDOM_STATE,
    )

    display_columns = [
        "reference_model",
        "candidate_model",
        "validation_samples",
        "unique_customers",
        "reference_ap",
        "candidate_ap",
        "observed_ap_difference",
        "ci_lower",
        "ci_upper",
        "bootstrap_mean_difference",
        "bootstrap_positive_fraction",
        "valid_iterations",
        "skipped_single_class",
    ]

    print("\n=== BOOTSTRAP COMPARISON RESULTS ===")

    print(
        results[
            display_columns
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    print("\n=== INTERPRETATION ===")

    for _, row in results.iterrows():
        lower = row["ci_lower"]
        upper = row["ci_upper"]

        print(
            f"\n{row['candidate_model']} minus "
            f"{row['reference_model']}"
        )

        print(
            "Observed AP difference: "
            f"{row['observed_ap_difference']:+.6f}"
        )

        print(
            "95% percentile interval: "
            f"[{lower:+.6f}, {upper:+.6f}]"
        )

        if lower > 0:
            print(
                "Interval lies entirely above zero."
            )
        elif upper < 0:
            print(
                "Interval lies entirely below zero."
            )
        else:
            print(
                "Interval includes zero: the observed "
                "advantage is not clearly distinguishable "
                "from zero under this bootstrap procedure."
            )

    print("\n=== DATA INTEGRITY ===")
    print("Model fitting: train only")
    print("Model comparison: validation only")
    print("Bootstrap unit: unique customer")
    print("Paired resampling: YES")
    print("Embargo predictions: NONE")
    print("Held-out test predictions: NONE")
    print("Customer-level exports: NONE")

    print("\n=== LIMITATIONS ===")
    print(
        "Intervals describe conditional validation "
        "resampling uncertainty."
    )
    print(
        "They do not correct for repeated model selection "
        "on the same validation window."
    )
    print(
        "Customer clustering does not establish robustness "
        "to future temporal distribution shifts."
    )


if __name__ == "__main__":
    main()
