# Historical RFM Feature Validation

## Validation status

PASSED — Real-data validation, 18 November 2026.

Branch: `feat/temporal-feature-engineering`

## Dataset and integration

| Metric | Result |
|---|---:|
| Qualifying paid transaction lines | 791,014 |
| Aggregated purchase events | 36,939 |
| Labeled customer snapshots | 77,165 |
| Historical RFM feature rows | 77,165 |
| Successfully joined rows | 77,165 |
| Duplicate feature snapshot keys | 0 |
| Missing RFM feature values | 0 |

Feature-label join keys:
- `Customer ID`
- `ObservationDate`

## Temporal methodology

Historical RFM features use only purchase events with:

`InvoiceDate < ObservationDate`

The observation cutoff is midnight at the start of the
observation date.

Purchases at or after the cutoff are excluded from historical
features. Future labels use the separate 60-day prediction window.

## Historical feature statistics

| Statistic | Recency (days) | Frequency | Monetary (GBP) | Average order value (GBP) |
|---|---:|---:|---:|---:|
| Count | 77,165 | 77,165 | 77,165 | 77,165 |
| Mean | 132.64 | 4.57 | 2,107.79 | 377.33 |
| Std | 131.80 | 8.87 | 9,572.41 | 516.22 |
| Minimum | 0.16 | 1 | 1.30 | 1.30 |
| 25th percentile | 30.30 | 1 | 300.14 | 177.44 |
| Median | 86.55 | 2 | 671.34 | 285.60 |
| 75th percentile | 197.59 | 5 | 1,686.41 | 421.87 |
| Maximum | 668.59 | 330 | 501,489.15 | 14,844.77 |

## Automated tests

19 feature tests passed:
- 11 purchase-event aggregation tests
- 8 historical RFM tests

Tests include cutoff exclusion, future-transaction independence,
customer isolation, duplicate-key rejection, and input immutability.

## Scope and limitations

- Real-data validation confirmed complete snapshot coverage,
  successful joins, positive historical values, and no missing
  RFM values.
- Synthetic unit tests verified important temporal leakage
  boundaries; this does not constitute an exhaustive proof
  against every possible leakage source.
- Monetary features represent qualifying gross purchase values,
  not net revenue after refunds.
- Stock code M remains included under the provisional baseline
  policy; sensitivity analysis is planned.
- Large spending outliers require consideration during
  downstream model preprocessing.
- No customer-level records are stored in this evidence file.

## Result

REAL-DATA HISTORICAL RFM VALIDATION: PASSED
