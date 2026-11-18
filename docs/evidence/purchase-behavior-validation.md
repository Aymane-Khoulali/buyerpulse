# BuyerPulse — Historical Purchase-Behavior Validation

## Validation status

PASSED — 18 November 2026

Branch: `feat/temporal-feature-engineering`

## Purpose

Validate two additional historical customer features:

1. `avg_days_between_orders`
2. `purchase_frequency_30d`

Both features are computed using purchase events strictly before
the monthly observation cutoff.

## Real-data validation

| Metric | Result |
|---|---:|
| Qualifying paid transaction lines | 791,014 |
| Aggregated purchase events | 36,939 |
| Labeled customer snapshots | 77,165 |
| Generated feature rows | 77,165 |
| Successfully matched snapshot keys | 77,165 |
| Missing values in new features | 0 |
| Single-purchase snapshots | 26,910 |
| Snapshots with zero purchases in previous 30 days | 57,900 |

## Feature statistics

| Statistic | Avg days between orders | Purchase frequency 30d |
|---|---:|---:|
| Count | 77,165 | 77,165 |
| Mean | 47.67 | 0.36 |
| Standard deviation | 64.61 | 0.88 |
| Minimum | 0.00 | 0 |
| 25th percentile | 0.00 | 0 |
| Median | 27.99 | 0 |
| 75th percentile | 69.89 | 0 |
| Maximum | 655.07 | 40 |

## Feature definitions

### Average days between orders

For each customer snapshot:

- Select purchase events with `InvoiceDate < ObservationDate`.
- Sort historical events chronologically.
- Calculate elapsed time between consecutive events.
- Calculate the arithmetic mean of these intervals.
- Assign 0.0 when only one historical event exists.

The value 0.0 for single-purchase customers is an explicit
modeling convention indicating no observed purchase interval.

### Purchase frequency over 30 days

Count purchase events within:

`[ObservationDate - 30 days, ObservationDate)`

The lower boundary is inclusive, and the observation cutoff
is exclusive.

## Verification

27 feature tests passed:

- 11 purchase-event aggregation tests
- 8 historical RFM tests
- 8 purchase-behavior tests

The dedicated purchase-behavior tests cover:

- Exact interval calculations
- Single-order behavior
- Inclusive 30-day lower boundary
- Exclusive observation cutoff
- No recent purchases
- Simultaneous purchase timestamps
- Future-event leakage protection
- Multiple observation snapshots
- Customer-specific aggregation

Real-data checks confirmed:

- One-to-one compatibility with labeled snapshots
- No missing values in either new feature
- Nonnegative feature values
- 30-day frequency never exceeds historical frequency
- Single-purchase customers have zero average interval

## Interpretation and limitations

The median average interval is 27.99 days across all
snapshots, including the defined zero values.

57,900 snapshots have no purchases within their preceding
30-day window.

The results describe customer-snapshot observations, not
independent unique customers.

The automated tests verify specific temporal leakage
boundaries, while the full-dataset checks validate feature
completeness and consistency.

The provisional inclusion of stock code M remains unchanged.
No customer-level records are stored in this document.

## Result

REAL-DATA PURCHASE-BEHAVIOR VALIDATION: PASSED
