"""Standalone inference for the exported BuyerPulse model.

Load only trusted model artifacts generated locally.
"""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.model import FEATURE_COLUMNS

ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "artifacts/models"


def predict_frame(model, frame, threshold=0.5):
    missing = set(FEATURE_COLUMNS) - set(frame.columns)

    if missing:
        raise ValueError(
            f"Missing required features: {sorted(missing)}"
        )

    if frame.empty:
        raise ValueError("Input dataset cannot be empty.")

    features = frame.loc[:, list(FEATURE_COLUMNS)].apply(
        pd.to_numeric, errors="raise"
    )

    if not np.isfinite(
        features.to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Input contains missing or non-finite values."
        )

    scores = model.predict_proba(features)[:, 1]

    result = frame.copy()

    result["repeat_purchase_probability"] = scores

    result["repeat_purchase_prediction"] = (
        scores >= threshold
    ).astype(int)

    return result


def main():
    parser = argparse.ArgumentParser(
        description="BuyerPulse standalone inference"
    )

    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)

    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    args = parser.parse_args()

    if args.input.resolve() == args.output.resolve():
        raise ValueError(
            "Input and output must be different files."
        )

    model_path = args.model_dir / "buyerpulse_stacking.joblib"

    metadata = json.loads(
        (args.model_dir / "metadata.json").read_text()
    )

    digest = hashlib.sha256(
        model_path.read_bytes()
    ).hexdigest()

    if digest != metadata["model_sha256"]:
        raise ValueError("Model artifact checksum mismatch.")

    if metadata["features"] != list(FEATURE_COLUMNS):
        raise ValueError("Model feature schema mismatch.")

    model = joblib.load(model_path)

    frame = pd.read_csv(args.input)

    result = predict_frame(
        model,
        frame,
        threshold=metadata["threshold"],
    )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.to_csv(args.output, index=False)

    print("=== BUYERPULSE INFERENCE ===")
    print("Input observations:", len(result))
    print("Threshold:", metadata["threshold"])
    print("Positive predictions:",
          result["repeat_purchase_prediction"].sum())
    print("Output:", args.output)
    print("Model fitting performed: NO")


if __name__ == "__main__":
    main()
