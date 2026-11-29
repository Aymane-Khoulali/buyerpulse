
# BuyerPulse — Reproducible Training Dataset Pipeline

## Overview

BuyerPulse predicts whether an existing customer will make
another qualifying purchase within the next 60 days.

The training dataset is generated from the UCI Online Retail II
workbook using a deterministic, chronological pipeline.

## Requirements

- Python 3.12
- Dependencies from `requirements.txt`
- Original Online Retail II Excel workbook
- BuyerPulse repository with the validated source modules

The workbook must be located at:

`data/raw/online_retail_II.xlsx`

The raw workbook and generated customer-level datasets are
excluded from Git.

## Build the dataset

From the repository root, activate the project environment:

```bash
source .venv/bin/activate
```

Then execute:

```bash
python scripts/build_training_dataset.py
```

The default output is:

`data/processed/buyerpulse_training.csv`

To intentionally regenerate an existing output:

```bash
python scripts/build_training_dataset.py --overwrite
```

The builder refuses to overwrite existing files unless the
`--overwrite` argument is supplied.

## Processing stages

1. Load both worksheets from Online Retail II.
2. Remove validated cross-year overlapping records.
3. Apply qualifying paid-purchase cleaning rules.
4. Aggregate transaction lines into customer-invoice events.
5. Generate historical customer snapshots and binary 60-day labels.
6. Generate six historical RFM and purchase-behavior features.
7. Generate historical product diversity from StockCode identifiers.
8. Assemble all seven features with the original labels and partitions.
9. Validate the resulting training table.
10. Export the CSV and calculate its SHA-256 checksum.

## Temporal conventions

Observation dates represent midnight at the start of each month.

Historical feature window:

`InvoiceDate < ObservationDate`

Future label window:

`[ObservationDate, ObservationDate + 60 days)`

Only eligible customers with observable future label windows
receive training snapshots.

## Training dataset schema

The output contains 11 columns:

| Column | Role |
|---|---|
| Customer ID | Customer identifier |
| ObservationDate | Prediction cutoff |
| recency_days | Historical feature |
| frequency | Historical feature |
| monetary | Historical feature |
| average_order_value | Historical feature |
| avg_days_between_orders | Historical feature |
| purchase_frequency_30d | Historical feature |
| unique_products | Historical feature |
| repeat_purchase_60d | Binary target |
| partition | Chronological split |

## Expected reference counts

Validated against the project's current Online Retail II workbook:

| Metric | Expected |
|---|---:|
| Qualifying paid transaction lines | 791,014 |
| Purchase events | 36,939 |
| Customer snapshots | 77,165 |
| Training table columns | 11 |
| Historical numerical features | 7 |
| Train snapshots | 32,873 |
| Validation snapshots | 9,538 |
| Test snapshots | 15,830 |
| Embargo snapshots | 18,924 |

These reference counts support reproducibility checks. They are
not hardcoded requirements for arbitrary replacement datasets.

## Modeling partition policy

- **Train:** April 2010–January 2011
- **Embargo:** February–March 2011
- **Validation:** April–May 2011
- **Embargo:** June–July 2011
- **Test:** August–October 2011

Embargo rows remain present in the complete dataset for auditing,
but must not enter model fitting, hyperparameter selection, or
final test scoring.

Preprocessing must be fitted on training records only.

The validation partition is used for model selection.

The test partition is reserved for final evaluation.

The primary evaluation metric is average precision.

## Data protection

- Raw files remain under `data/raw/`.
- Generated datasets remain under `data/processed/`.
- The builder rejects output paths outside `data/processed/`.
- Both directories are excluded from version control.
- Customer-level exports must never be committed.
- Only aggregated validation statistics belong in documentation.

## Validation and testing

Run the complete automated test suite:

```bash
python -m pytest -q
```

Reference result at the time of documentation:

`119 passed`

The builder has also been validated against the full workbook.

Observed reference output:

- 77,165 rows
- 11 columns
- Seven historical numerical predictors
- Zero missing values
- Zero duplicate customer-snapshot keys
- Correct chronological partition counts
- SHA-256 verification successful

Reference CSV SHA-256:

`c68b73c3c53e8d7e986a5dce9863747e71372acd7d65c6c86ef6d6b96bb9b16a`

The reference hash applies to the exact exported CSV bytes from
the validated build. Different dependency versions or export
formatting may change file bytes without changing the dataset's
logical contents.

## Known limitations

- Monetary features describe qualifying gross purchase values,
  not net revenue after returns.
- Stock code `M` remains provisionally included.
- Single-purchase customers receive zero for average observed
  days between orders.
- Extreme monetary values require consideration during modeling.
- Multiple snapshots can belong to the same customer.
- Automated tests and temporal checks reduce leakage risk but
  cannot establish the absence of every possible leakage source.

## Next steps

Implement baseline classifiers:

1. Logistic Regression
2. K-Nearest Neighbors
3. Decision Tree

Fit preprocessing on the train partition only, tune using
validation data, and reserve the test partition for final scoring.
