# BuyerPulse — Training Dataset Assembly Validation

## Validation status

PASSED — 18 November 2026

Branch: `feat/training-dataset-assembly`

## Dataset construction

The complete training dataset is assembled from:

1. Validated 60-day customer repurchase labels.
2. Historical RFM and purchase-behavior features.
3. Historical product-diversity features.

Customer-snapshot join keys:

- `Customer ID`
- `ObservationDate`

All features use historical information strictly before the
observation cutoff.

## Dataset summary

| Metric | Value |
|---|---:|
| Qualifying transaction lines | 791,014 |
| Aggregated purchase events | 36,939 |
| Labeled customer snapshots | 77,165 |
| Assembled training rows | 77,165 |
| Training table columns | 11 |
| Numerical predictors | 7 |
| Modeling rows excluding embargo | 58,241 |
| Embargo rows retained for audit | 18,924 |
| Missing values | 0 |
| Duplicate snapshot keys | 0 |

## Numerical features

1. `recency_days`
2. `frequency`
3. `monetary`
4. `average_order_value`
5. `avg_days_between_orders`
6. `purchase_frequency_30d`
7. `unique_products`

Target: `repeat_purchase_60d`

Partition: `partition`

## Chronological partition distribution

| Partition | Snapshots | Target 0 | Target 1 |
|---|---:|---:|---:|
| Train | 32,873 | 20,223 | 12,650 |
| Embargo | 18,924 | 13,901 | 5,023 |
| Validation | 9,538 | 6,823 | 2,715 |
| Test | 15,830 | 10,687 | 5,143 |
| Total | 77,165 | 51,634 | 25,531 |

## Observation cutoffs

| Partition | First cutoff | Last cutoff | Months |
|---|---|---|---:|
| Train | 2010-04-01 | 2011-01-01 | 10 |
| Embargo | 2011-02-01 | 2011-07-01 | 4 |
| Validation | 2011-04-01 | 2011-05-01 | 2 |
| Test | 2011-08-01 | 2011-10-01 | 3 |

The four embargo cutoffs occur in two distinct periods:
February-March 2011 and June-July 2011.

## Validation checks

PASSED:

- Exact 77,165-row assembly
- Exact 11-column output schema
- Unique customer-snapshot keys
- No missing values
- All numerical features finite
- Binary target labels preserved
- Original label records preserved after assembly
- Correct partition assignment for every cutoff
- No embargo rows included in the modeling subset
- All seven historical features present

## Modeling safeguards

- Embargo snapshots must not enter model fitting,
  hyperparameter selection, or final test scoring.
- Preprocessing transformations must be fitted on the
  training partition only.
- Model selection uses the validation partition.
- The test partition is reserved for final evaluation.
- The primary evaluation metric is average precision.
- Customer snapshots are repeated longitudinal observations;
  future evaluation should acknowledge customer dependence.

## Limitations

- The dataset was assembled and validated in memory.
- A reproducible end-to-end dataset-generation entry point
  remains to be implemented.
- No customer-level dataset is committed to this repository.
- Manual StockCode M remains provisionally included.
- Monetary features represent qualifying gross purchase values.
- Temporal boundary tests and dataset checks reduce leakage
  risk but are not an exhaustive proof against all leakage.

## Result

REAL-DATA TRAINING ASSEMBLY VALIDATION: PASSED
