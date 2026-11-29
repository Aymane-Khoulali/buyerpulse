# BuyerPulse — Historical Product-Diversity Validation

## Validation status

PASSED — 18 November 2026

Branch: feat/temporal-feature-engineering

## Purpose

Validate the seventh planned historical customer feature:

`unique_products`

The feature counts distinct normalized StockCode identifiers
purchased by each customer strictly before the observation cutoff.

## Product identifier policy

- StockCode identifiers are converted to stripped strings.
- Integer and string representations of the same code are unified.
- Missing and blank identifiers are rejected.
- Stock code M remains included provisionally.
- No customer-level records are stored in this evidence document.

## Source-data audit

| Metric | Value |
|---|---:|
| Qualifying paid transaction lines | 791,014 |
| Distinct raw StockCodes | 4,630 |
| Distinct normalized StockCodes | 4,630 |
| Missing normalized StockCodes | 0 |
| Blank normalized StockCodes | 0 |
| Manual M transaction lines | 691 |

## Product-diversity statistics

| Statistic | unique_products |
|---|---:|
| Count | 77,165 |
| Mean | 63.42 |
| Standard deviation | 88.85 |
| Minimum | 1 |
| 25th percentile | 16 |
| Median | 36 |
| 75th percentile | 77 |
| Maximum | 2,349 |

## Seven-feature matrix validation

| Metric | Value |
|---|---:|
| Purchase events | 36,939 |
| Labeled customer snapshots | 77,165 |
| RFM and behavior feature rows | 77,165 |
| Product-diversity feature rows | 77,165 |
| Combined feature rows | 77,165 |
| Joined training rows | 77,165 |
| Numerical features | 7 |
| Missing feature values | 0 |
| Unmatched customer-snapshot keys | 0 |

Target distribution:

| Target | Snapshots |
|---|---:|
| No repeat purchase within 60 days (0) | 51,634 |
| Repeat purchase within 60 days (1) | 25,531 |

## Temporal methodology

All historical features are calculated using information strictly
before the monthly observation cutoff:

InvoiceDate < ObservationDate

The cutoff represents midnight at the beginning of the
observation date.

The future target window is:

[ObservationDate, ObservationDate + 60 days)

This separation prevents transactions at or after the cutoff
from entering historical features.

## Automated testing

92 tests passed:

- 25 data-cleaning tests
- 11 purchase-event aggregation tests
- 8 historical RFM tests
- 8 purchase-behavior tests
- 28 temporal target-labeling tests
- 12 product-diversity test cases

Product-diversity tests cover repeated products, mixed identifier
types, cutoff boundaries, future-data exclusion, customer isolation,
manual M inclusion, invalid identifiers, duplicate snapshot keys,
and input preservation.

## Limitations and next steps

- The seven-feature matrix was constructed and validated in memory.
- A reproducible training-table assembly module remains to be built.
- Chronological train, validation, embargo, and test partitions
  must be enforced during modeling.
- Monetary outliers and provisional manual StockCode entries
  require downstream sensitivity analysis.
- Automated boundary tests and full-dataset consistency checks
  reduce leakage risk but do not prove the absence of every
  possible source of temporal leakage.

## Result

SEVEN-FEATURE TRAINING MATRIX VALIDATION: PASSED
