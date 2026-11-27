"""Build a machine-readable catalog of documented BuyerPulse tuning runs.

Reads only the existing Markdown experiment report.
Does not load datasets, train models, or evaluate the held-out test.
"""

from pathlib import Path
import csv

REPORT_PATH = Path("docs/experiments/model-tuning.md")
OUTPUT_PATH = Path("reports/tables/model_tuning_catalog.csv")

SECTION_START = "## 5. Complete Validation Results"
SECTION_END = "## 6. Best Tuned Candidate Per Model"

FIELDNAMES = [
    "model",
    "configuration",
    "evaluation_partition",
    "average_precision",
    "roc_auc",
    "f1",
]


def parse_tuning_results(markdown: str) -> list[dict]:
    if SECTION_START not in markdown or SECTION_END not in markdown:
        raise ValueError("Required tuning report sections not found.")

    section = markdown.split(SECTION_START, 1)[1].split(
        SECTION_END, 1
    )[0]

    records = []

    for line in section.splitlines():
        line = line.strip()

        if not line.startswith("|"):
            continue

        parts = [part.strip() for part in line.strip("|").split("|")]

        if len(parts) != 5:
            continue

        model, configuration, ap_text, auc_text, f1_text = parts

        if model == "Model" or set(model) == {"-"}:
            continue

        try:
            ap = float(ap_text)
            auc = float(auc_text)
            f1 = float(f1_text)
        except ValueError as exc:
            raise ValueError(
                f"Invalid metric values in report row: {line}"
            ) from exc

        for name, value in (
            ("average_precision", ap),
            ("roc_auc", auc),
            ("f1", f1),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"{name} outside [0, 1]: {value}"
                )

        records.append({
            "model": model,
            "configuration": configuration,
            "evaluation_partition": "validation",
            "average_precision": ap,
            "roc_auc": auc,
            "f1": f1,
        })

    if len(records) != 15:
        raise ValueError(
            f"Expected 15 documented configurations, found {len(records)}."
        )

    unique_runs = {
        (row["model"], row["configuration"])
        for row in records
    }

    if len(unique_runs) != len(records):
        raise ValueError("Duplicate model configurations detected.")

    return records


def main() -> None:
    markdown = REPORT_PATH.read_text(encoding="utf-8")
    records = parse_tuning_results(markdown)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)

    print("=== BUYERPULSE TUNING EXPERIMENT CATALOG ===")
    print(f"Source: {REPORT_PATH}")
    print(f"Output: {OUTPUT_PATH}")
    print(f"Documented configurations: {len(records)}")

    print("\n=== TOP CONFIGURATIONS BY VALIDATION AP ===")

    for row in sorted(
        records,
        key=lambda item: item["average_precision"],
        reverse=True,
    )[:5]:
        print(
            f"{row['model']:22s} "
            f"{row['configuration']:25s} "
            f"AP={row['average_precision']:.6f} "
            f"F1={row['f1']:.6f}"
        )

    print("\nNo model training or held-out evaluation performed.")


if __name__ == "__main__":
    main()
