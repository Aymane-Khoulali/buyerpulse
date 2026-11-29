"""Build the BuyerPulse dataset and export the frozen model configuration."""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.build_training_dataset import DEFAULT_INPUT, DEFAULT_OUTPUT

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = ROOT / "models"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument(
        "--reuse-processed", action="store_true",
        help="Reuse the local processed CSV. The exporter still verifies its checksum.",
    )
    parser.add_argument(
        "--overwrite-model", action="store_true",
        help="Replace the model and metadata in the selected output directory.",
    )
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    if not args.overwrite_model and any(
        (output_dir / name).exists() for name in ("buyerpulse_stacking.joblib", "metadata.json")
    ):
        parser.error("Model outputs already exist. Choose another output directory or use --overwrite-model.")

    def export_model(dataset):
        command = [
            sys.executable, "-m", "scripts.export_final_model",
            "--dataset", str(dataset), "--output-dir", str(output_dir),
        ]
        if args.overwrite_model:
            command.append("--overwrite")
        subprocess.run(command, cwd=ROOT, check=True)

    if args.reuse_processed:
        export_model(DEFAULT_OUTPUT)
        return

    DEFAULT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DEFAULT_OUTPUT.parent) as directory:
        dataset = Path(directory) / DEFAULT_OUTPUT.name
        subprocess.run(
            [
                sys.executable, "-m", "scripts.build_training_dataset",
                "--input", str(args.input.resolve()), "--output", str(dataset),
            ],
            cwd=ROOT, check=True,
        )
        export_model(dataset)


if __name__ == "__main__":
    main()
