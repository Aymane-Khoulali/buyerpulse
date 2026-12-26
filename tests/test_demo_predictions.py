"""Verify the documented scoring command without the retail workbook."""

from pathlib import Path
import subprocess
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "artifacts" / "demo"


def test_saved_model_scores_synthetic_profiles(tmp_path):
    """Check the published demo against the trusted, committed model."""
    output = tmp_path / "scores.csv"
    subprocess.run(
        [
            sys.executable,
            "test.py",
            "--input",
            str(DEMO / "sample_input.csv"),
            "--output",
            str(output),
        ],
        cwd=ROOT,
        check=True,
    )
    pd.testing.assert_frame_equal(
        pd.read_csv(output),
        pd.read_csv(DEMO / "sample_predictions.csv"),
        check_exact=False,
        rtol=1e-7,
        atol=1e-9,
    )
