"""Catalog the seven advanced BuyerPulse supervised model experiments.

Source of truth: existing Git-tracked baseline experiment reports.
No model fitting, dataset loading, or held-out evaluation.
"""

import csv
import json
import math
import re
from pathlib import Path


EXPERIMENTS = {
    "Random Forest": "random-forest-baseline.md",
    "Bagging": "bagging-baseline.md",
    "AdaBoost": "adaboost-baseline.md",
    "XGBoost": "xgboost-baseline.md",
    "Chronological Stacking": "stacking-baseline.md",
    "LDA": "lda-baseline.md",
    "QDA": "qda-baseline.md",
}

REPORT_DIR = Path("docs/experiments")
OUTPUT_PATH = Path("reports/tables/advanced_model_catalog.csv")

METRICS = {
    "Average Precision": "average_precision",
    "ROC-AUC": "roc_auc",
    "Precision": "precision",
    "Recall": "recall",
    "F1": "f1",
    "True negatives": "tn",
    "False positives": "fp",
    "False negatives": "fn",
    "True positives": "tp",
}

FIELDNAMES = [
    "model",
    "experiment_type",
    "evaluation_partition",
    "configuration_json",
    "average_precision",
    "roc_auc",
    "precision",
    "recall",
    "f1",
    "tn",
    "fp",
    "fn",
    "tp",
    "source_report",
]


def section(markdown, heading):
    """Extract a numbered Markdown section without crossing sections."""
    pattern = (
        rf"(?ms)^## \d+\. {re.escape(heading)}\s*$"
        rf"(.*?)"
        rf"(?=^## \d+\. |\Z)"
    )
    match = re.search(pattern, markdown)

    if match is None:
        raise ValueError(f"Missing section: {heading}")

    return match.group(1)


def table_rows(content):
    """Read simple two-column Markdown tables."""
    rows = {}

    for line in content.splitlines():
        stripped = line.strip()

        if not stripped.startswith("|"):
            continue

        cells = [
            value.strip()
            for value in stripped.strip("|").split("|")
        ]

        if len(cells) != 2:
            continue

        key, value = cells

        if not key or key in ("Metric", "Parameter"):
            continue

        if re.fullmatch(r"[-:\s]+", key):
            continue

        rows[key] = value

    return rows


def parse_report(model, report_path):
    markdown = report_path.read_text(encoding="utf-8")

    validation = section(markdown, "Validation Results")
    metric_rows = table_rows(validation)

    result = {
        "model": model,
        "experiment_type": "baseline",
        "evaluation_partition": "validation",
    }

    for label, column in METRICS.items():
        if label not in metric_rows:
            raise ValueError(
                f"{model}: missing validation metric {label}"
            )

        raw = metric_rows[label].replace(",", "")

        if column in ("tn", "fp", "fn", "tp"):
            result[column] = int(raw)
            if result[column] < 0:
                raise ValueError(f"{model}: negative count")
        else:
            value = float(raw)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(
                    f"{model}: invalid {column}={value}"
                )
            result[column] = value

    if sum(result[key] for key in ("tn", "fp", "fn", "tp")) != 9538:
        raise ValueError(
            f"{model}: confusion matrix does not sum to 9538"
        )

    if model == "Chronological Stacking":
        architecture = section(markdown, "Ensemble Architecture")
        folds = section(markdown, "Leakage-Safe Chronological Methodology")

        required = (
            "Logistic Regression",
            "Random Forest",
            "XGBoost",
            "max_iter=2000",
            "random_state=42",
        )

        for phrase in required:
            if phrase not in architecture:
                raise ValueError(
                    f"Stacking architecture missing {phrase}"
                )

        if "Seven forward-chaining folds" not in folds:
            raise ValueError("Stacking folds not documented")

        configuration = {
            "base_models": [
                "Logistic Regression",
                "Random Forest",
                "XGBoost",
            ],
            "base_configurations": (
                "Documented baseline pipelines"
            ),
            "meta_classifier": "LogisticRegression",
            "meta_max_iter": 2000,
            "meta_random_state": 42,
            "forward_chaining_folds": 7,
            "label_horizon_days": 60,
        }
    else:
        configuration_section = section(
            markdown, "Model Configuration"
        )
        configuration = table_rows(configuration_section)

        if not configuration:
            raise ValueError(
                f"{model}: configuration table is empty"
            )

        if model == "Bagging":
            configuration["base_estimator"] = "DecisionTreeClassifier"
        elif model == "AdaBoost":
            configuration["base_estimator"] = "DecisionTreeClassifier"
        elif model == "LDA":
            configuration["pipeline"] = (
                "StandardScaler -> LinearDiscriminantAnalysis"
            )
        elif model == "QDA":
            configuration["pipeline"] = (
                "StandardScaler -> QuadraticDiscriminantAnalysis"
            )

    result["configuration_json"] = json.dumps(
        configuration,
        sort_keys=True,
        ensure_ascii=False,
    )
    result["source_report"] = str(report_path)

    return result


def build_catalog():
    records = []

    for model, filename in EXPERIMENTS.items():
        path = REPORT_DIR / filename

        if not path.is_file():
            raise FileNotFoundError(path)

        records.append(parse_report(model, path))

    if len(records) != 7:
        raise ValueError("Expected seven advanced model records")

    return records


def main():
    records = build_catalog()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=FIELDNAMES,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(records)

    print("=== ADVANCED BUYERPULSE MODEL CATALOG ===")
    print(f"Output: {OUTPUT_PATH}")
    print(f"Models: {len(records)}")
    print()

    for row in sorted(
        records,
        key=lambda item: item["average_precision"],
        reverse=True,
    ):
        print(
            f"{row['model']:24s} "
            f"AP={row['average_precision']:.6f} "
            f"F1={row['f1']:.6f} "
            f"FN={row['fn']}"
        )

    print("\nNo model training or test evaluation performed.")


if __name__ == "__main__":
    main()
