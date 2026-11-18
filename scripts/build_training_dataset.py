
"""Reproducibly build BuyerPulse's validated training dataset.

Usage:
    python scripts/build_training_dataset.py

Optional:
    python scripts/build_training_dataset.py --overwrite

Generated datasets stay under data/processed/, which is Git-ignored.
"""

import argparse
import hashlib
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.cleaning import (  # noqa: E402
    filter_valid_purchases,
    remove_cross_year_overlap,
)
from src.features import (  # noqa: E402
    build_historical_rfm,
    build_purchase_events,
)
from src.product_features import (  # noqa: E402
    build_historical_product_diversity,
)
from src.target_labeling import (  # noqa: E402
    generate_target_labels,
    monthly_observation_schedule,
)
from src.training_dataset import (  # noqa: E402
    FEATURE_COLUMNS,
    TRAINING_COLUMNS,
    assemble_training_dataset,
)


DEFAULT_INPUT = PROJECT_ROOT / "data/raw/online_retail_II.xlsx"
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "data/processed/buyerpulse_training.csv"
)

PROCESSED_DIRECTORY = (
    PROJECT_ROOT / "data/processed"
).resolve()


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Build the validated BuyerPulse customer-snapshot "
            "training dataset."
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Input Online Retail II Excel workbook.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output CSV inside data/processed/.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing an existing local CSV.",
    )

    return parser.parse_args()


def validate_output_location(output_path: Path) -> Path:
    """Allow output files only inside the ignored processed directory."""
    output_path = output_path.expanduser().resolve()

    if not output_path.is_relative_to(PROCESSED_DIRECTORY):
        raise ValueError(
            "Output must remain inside data/processed/."
        )

    if output_path.suffix.lower() != ".csv":
        raise ValueError("Output filename must end in .csv.")

    return output_path


def load_raw_transactions(workbook: Path) -> pd.DataFrame:
    """Load and combine both years using the merged cleaning policy."""
    workbook = workbook.expanduser().resolve()

    if not workbook.is_file():
        raise FileNotFoundError(
            f"Input workbook not found: {workbook}"
        )

    print("Loading Online Retail II workbook...")

    first = pd.read_excel(
        workbook,
        sheet_name="Year 2009-2010",
    )

    second = pd.read_excel(
        workbook,
        sheet_name="Year 2010-2011",
    )

    combined, _ = remove_cross_year_overlap(
        first,
        second,
    )

    return combined


def build_dataset(
    combined: pd.DataFrame,
) -> pd.DataFrame:
    """Execute the complete validated BuyerPulse pipeline."""
    print("Cleaning qualifying paid purchases...")

    cleaned = filter_valid_purchases(combined)

    print("Aggregating purchase events...")

    events = build_purchase_events(cleaned)

    print("Generating temporal target labels...")

    labels = generate_target_labels(
        cleaned_transactions=cleaned,
        observation_dates=monthly_observation_schedule(),
        data_end=combined["InvoiceDate"].max(),
        horizon_days=60,
    )

    print("Building historical RFM and behavior features...")

    rfm = build_historical_rfm(
        purchase_events=events,
        snapshots=labels,
    )

    print("Building historical product diversity...")

    products = build_historical_product_diversity(
        cleaned_purchases=cleaned,
        snapshots=labels,
    )

    print("Assembling validated training table...")

    training = assemble_training_dataset(
        labels=labels,
        rfm_features=rfm,
        product_features=products,
    )

    if training.columns.tolist() != TRAINING_COLUMNS:
        raise AssertionError(
            "Unexpected training dataset schema."
        )

    if not training[FEATURE_COLUMNS].notna().all().all():
        raise AssertionError(
            "Missing training feature values."
        )

    values = training[FEATURE_COLUMNS].to_numpy(
        dtype="float64"
    )

    if not np.isfinite(values).all():
        raise AssertionError(
            "Non-finite training feature values."
        )

    if len(training) != len(labels):
        raise AssertionError(
            "Feature-label row count mismatch."
        )

    print("\nPIPELINE SUMMARY")
    print("=" * 55)
    print("Qualifying paid lines:", len(cleaned))
    print("Purchase events:", len(events))
    print("Labeled snapshots:", len(labels))
    print("Training rows:", len(training))
    print("Training columns:", len(training.columns))
    print("Numerical features:", len(FEATURE_COLUMNS))

    print("\nPartition counts:")
    print(
        training["partition"]
        .value_counts()
        .reindex(["train", "embargo", "validation", "test"])
        .to_string()
    )

    return training


def save_training_csv(
    training: pd.DataFrame,
    output_path: Path,
    overwrite: bool = False,
) -> str:
    """Save locally with a temporary file and SHA-256 checksum."""
    output_path = validate_output_location(output_path)

    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}. "
            "Use --overwrite to replace it intentionally."
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".csv",
            prefix=".buyerpulse_",
            dir=output_path.parent,
            delete=False,
            encoding="utf-8",
            newline="",
        ) as temporary:
            temporary_path = Path(temporary.name)

            training.to_csv(
                temporary,
                index=False,
                float_format="%.12g",
            )

        if output_path.exists() and not overwrite:
            raise FileExistsError(
                f"Output already exists: {output_path}"
            )

        os.replace(
            temporary_path,
            output_path,
        )

    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    checksum = hashlib.sha256(
        output_path.read_bytes()
    ).hexdigest()

    return checksum


def main():
    args = parse_args()

    output_path = validate_output_location(args.output)

    # Refuse overwriting before spending time loading the workbook.
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}. "
            "Use --overwrite to replace it intentionally."
        )

    print("BUYERPULSE — REPRODUCIBLE TRAINING DATASET BUILD")
    print("=" * 60)

    combined = load_raw_transactions(args.input)

    training = build_dataset(combined)

    checksum = save_training_csv(
        training,
        output_path,
        overwrite=args.overwrite,
    )

    print("\nOUTPUT VALIDATION: PASSED")
    print("Output:", output_path)
    print("SHA-256:", checksum)
    print("Customer-level data remains excluded from Git.")


if __name__ == "__main__":
    main()
