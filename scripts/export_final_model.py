"""Export the frozen BuyerPulse model configuration."""

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.model import (
    FEATURE_COLUMNS,
    PARTITION_COLUMN,
    TARGET_COLUMN,
)
from src.stacking import ChronologicalStackingClassifier

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "data/processed/buyerpulse_training.csv"
MODEL_DIR = ROOT / "artifacts/models"

EXPECTED_SHA256 = (
    "c68b73c3c53e8d7e986a5dce9863747e"
    "71372acd7d65c6c86ef6d6b96bb9b16a"
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()

    model_path = output_dir / "buyerpulse_stacking.joblib"
    metadata_path = output_dir / "metadata.json"

    if not args.overwrite and (
        model_path.exists() or metadata_path.exists()
    ):
        raise FileExistsError(
            "Artifacts already exist. Use --overwrite explicitly."
        )

    digest = hashlib.sha256(args.dataset.read_bytes()).hexdigest()

    if digest != EXPECTED_SHA256:
        raise ValueError(
            "Dataset checksum differs from the frozen reference."
        )

    dataset = pd.read_csv(args.dataset)

    train = dataset.loc[
        dataset[PARTITION_COLUMN].eq("train")
    ].copy()

    assert len(train) == 32873
    assert train[TARGET_COLUMN].isin([0, 1]).all()
    assert train[TARGET_COLUMN].nunique() == 2

    X = train.loc[:, list(FEATURE_COLUMNS)]
    y = train[TARGET_COLUMN].astype(int)
    dates = pd.to_datetime(train["ObservationDate"])

    assert np.isfinite(X.to_numpy(dtype=float)).all()
    assert not train.duplicated(
        ["Customer ID", "ObservationDate"]
    ).any()

    print("=== FROZEN MODEL EXPORT ===")
    print("Dataset checksum verified.")
    print("Training rows:", len(train))
    print("Features:", len(FEATURE_COLUMNS))
    print("Training start:", dates.min())
    print("Training end:", dates.max())
    print("Fitting original Stacking configuration...")

    model = ChronologicalStackingClassifier(
        horizon_days=60
    )

    model.fit(X, y, dates)

    output_dir.mkdir(parents=True, exist_ok=True)

    sample = X.head(100)
    original_scores = model.predict_proba(sample)

    joblib.dump(model, model_path, compress=3)

    restored = joblib.load(model_path)
    restored_scores = restored.predict_proba(sample)

    np.testing.assert_allclose(
        original_scores,
        restored_scores,
        rtol=0,
        atol=1e-12,
    )

    metadata = {
        "model": "Chronological Stacking",
        "artifact_role": "Reconstruction of frozen configuration",
        "prediction_horizon_days": 60,
        "threshold": 0.5,
        "features": list(FEATURE_COLUMNS),
        "training_rows": len(train),
        "training_start": str(dates.min().date()),
        "training_end": str(dates.max().date()),
        "training_partition": "train",
        "random_state": 42,
        "dataset_sha256": digest,
        "model_sha256": hashlib.sha256(
            model_path.read_bytes()
        ).hexdigest(),
        "python_version": platform.python_version(),
        "packages": {
            package: version(package)
            for package in [
                "scikit-learn",
                "xgboost",
                "numpy",
                "pandas",
                "joblib",
            ]
        },
    }

    metadata_path.write_text(
        json.dumps(metadata, indent=2) + "\n"
    )

    print("\n=== EXPORT SUCCESSFUL ===")
    print("Model:", model_path)
    print("Metadata:", metadata_path)
    print("Serialization round-trip: PASS")
    print("Held-out evaluation repeated: NO")


if __name__ == "__main__":
    main()
