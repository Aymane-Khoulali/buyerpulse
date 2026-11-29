# BuyerPulse — Final Model Deployment

## Model identity

- Model: Chronological Stacking
- Base learners: Logistic Regression, Random Forest, XGBoost
- Meta-classifier: Logistic Regression
- Prediction horizon: 60 days
- Classification threshold: 0.50
- Original features: 7
- Random state: 42

## Training provenance

The exported artifact is a reconstruction of the frozen
model configuration using the original training partition.

- Training observations: 32,873
- First observation date: 2010-04-01
- Last observation date: 2011-01-01
- Dataset SHA-256 verified before fitting
- Validation and test observations excluded from fitting
- Held-out evaluation was not repeated
- No hyperparameter or threshold changes

The reconstructed artifact is not claimed to be the original
historically fitted binary.

## Model export

From the repository root, run the full workbook-to-model pipeline:

    python main.py

This writes to the Git-ignored `models/` directory. To export directly from an
already-built, checksum-matching local dataset:

    python -m scripts.export_final_model --output-dir models

Existing artifacts are protected against accidental
overwrite unless --overwrite is explicitly supplied.

## Saved artifacts

- artifacts/models/buyerpulse_stacking.joblib
- artifacts/models/metadata.json

Metadata records the feature schema, dataset checksum,
artifact checksum, training period and package versions.

Serialization round-trip verification passed.

Only load trusted model artifacts. Joblib deserialization
must not be used with untrusted files.

## Independent inference

    python test.py \
        --input artifacts/demo/sample_input.csv \
        --output models/buyerpulse_demo_predictions.csv

This defaults to the committed artifact. Supply `--model-dir models` to use a
locally reconstructed model.

Inference loads the fitted artifact without model training.

## Synthetic demonstration

| Profile | Score | Prediction |
|---|---:|---:|
| Frequent and recent | 0.760366 | 1 |
| Occasional | 0.324602 | 0 |
| Inactive | 0.141579 | 0 |

These are synthetic examples, not held-out evaluation results
or evidence of probability calibration.

## Automated verification

Date: 2026-11-29

- Existing regression tests: 805 passed
- New inference tests: 7 passed
- Complete suite: 812 passed
- Runtime: 10.74 seconds
- Serialization round-trip: PASS
- Independent inference: PASS

## Academic deliverables

- report_final/main.tex
- report_final/submission.tex
- reports/PDFs/Full Report BP.pdf
- reports/PDFs/Submission Report BP.pdf

The report source includes the comprehensive academic report,
concise submission, bibliography, figures and research tables.
