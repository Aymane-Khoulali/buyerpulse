"""Build the BuyerPulse unified validation leaderboard.

Selects the highest documented validation AP per algorithm
from the two existing experiment catalogs.

No dataset loading, fitting, predictions, or held-out test access.
"""

import csv
import json
import math
from pathlib import Path


TUNING_PATH = Path(
    "reports/tables/model_tuning_catalog.csv"
)
ADVANCED_PATH = Path(
    "reports/tables/advanced_model_catalog.csv"
)
OUTPUT_PATH = Path(
    "reports/tables/unified_model_leaderboard.csv"
)

EXPECTED_MODELS = {
    "Logistic Regression",
    "KNN",
    "Decision Tree",
    "Random Forest",
    "Bagging",
    "AdaBoost",
    "XGBoost",
    "Chronological Stacking",
    "LDA",
    "QDA",
}

FIELDNAMES = [
    "rank",
    "model",
    "configuration_type",
    "configuration_summary",
    "configuration_json",
    "evaluation_partition",
    "average_precision",
    "roc_auc",
    "f1",
    "source_report",
]


def load_catalog(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def validate_metric(record, metric):
    value = float(record[metric])

    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(
            f"Invalid {metric} for {record['model']}"
        )

    return value


def build_leaderboard(tuning, advanced):
    """Return exactly one highest-AP validation record per model."""
    candidates = []

    for record in tuning:
        if record["evaluation_partition"] != "validation":
            raise ValueError("Non-validation tuning result found")

        configuration = record["configuration"]

        candidates.append({
            "model": record["model"],
            "configuration_type": "tuned",
            "configuration_summary": configuration,
            "configuration_json": json.dumps({
                "reported_tuning_settings": configuration,
                "complete_estimator_parameters": (
                    "See corresponding model builder and tuning script"
                ),
            }, sort_keys=True),
            "evaluation_partition": "validation",
            "average_precision": validate_metric(
                record, "average_precision"
            ),
            "roc_auc": validate_metric(record, "roc_auc"),
            "f1": validate_metric(record, "f1"),
            "source_report": (
                "docs/experiments/model-tuning.md"
            ),
        })

    for record in advanced:
        if record["evaluation_partition"] != "validation":
            raise ValueError("Non-validation advanced result found")

        configuration = json.loads(
            record["configuration_json"]
        )

        if not isinstance(configuration, dict) or not configuration:
            raise ValueError("Invalid advanced configuration")

        candidates.append({
            "model": record["model"],
            "configuration_type": "baseline",
            "configuration_summary": "documented baseline",
            "configuration_json": json.dumps(
                configuration,
                sort_keys=True,
            ),
            "evaluation_partition": "validation",
            "average_precision": validate_metric(
                record, "average_precision"
            ),
            "roc_auc": validate_metric(record, "roc_auc"),
            "f1": validate_metric(record, "f1"),
            "source_report": record["source_report"],
        })

    if len(candidates) != 22:
        raise ValueError(
            f"Expected 22 experiment records, got {len(candidates)}"
        )

    selected = {}

    for record in candidates:
        model = record["model"]

        if (
            model not in selected
            or record["average_precision"]
            > selected[model]["average_precision"]
        ):
            selected[model] = record

    if set(selected) != EXPECTED_MODELS:
        raise ValueError(
            "The leaderboard does not cover exactly ten models"
        )

    ranked = sorted(
        selected.values(),
        key=lambda row: (
            -row["average_precision"],
            row["model"],
        ),
    )

    return [
        {"rank": index, **record}
        for index, record in enumerate(ranked, start=1)
    ]


def main():
    leaderboard = build_leaderboard(
        load_catalog(TUNING_PATH),
        load_catalog(ADVANCED_PATH),
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=FIELDNAMES,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(leaderboard)

    print("=== BUYERPULSE UNIFIED LEADERBOARD ===")
    print(f"Output: {OUTPUT_PATH}")
    print(f"Models: {len(leaderboard)}")
    print()

    for record in leaderboard:
        print(
            f"{record['rank']:2d}. "
            f"{record['model']:24s} "
            f"AP={record['average_precision']:.6f} "
            f"F1={record['f1']:.6f} "
            f"[{record['configuration_type']}]"
        )

    print("\nValidation results only.")
    print("No model training or held-out evaluation performed.")


if __name__ == "__main__":
    main()
