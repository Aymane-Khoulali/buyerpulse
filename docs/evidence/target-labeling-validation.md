
# BuyerPulse — Temporal Target Labeling Validation

## 1. Objective

Record reproducible evidence for Phase 4B:
60-Day Repurchase Target Generation & Validation.

This report covers synthetic tests, real-dataset
label generation, temporal partitions, and the
sensitivity of labels to manual `M` entries.

## 2. Implementation

Branch: `feat/temporal-target-labeling`

Source module: `src/target_labeling.py`

Tests: `tests/test_target_labeling.py`

Methodology: `docs/target-labeling-methodology.md`

Target: `repeat_purchase_60d`

Prediction unit: `(Customer ID, ObservationDate)`

Prediction horizon: 60 days.

### Temporal Boundaries

Historical purchases:

`InvoiceDate < ObservationDate`

Future target window:

`ObservationDate <= InvoiceDate < ObservationDate + 60 days`

Observation dates correspond to midnight at the
start of the calendar date.

The endpoint of the 60-day window is exclusive.

## 3. Dataset Preparation

Source: UCI Online Retail II.

The original workbook contains two worksheets.

| Cleaning stage | Transaction lines |
|---|---:|
| Original dataset | 1,067,371 |
| Cross-year overlap removed | 22,523 |
| Rows after overlap removal | 1,044,848 |
| Qualifying purchase lines | 791,014 |

The merged cleaning policy excludes `BANK CHARGES`
and provisionally retains eligible `M` entries.

The target-labeling module receives qualifying
transactions from the cleaning pipeline.

No additional permanent cleaning rules were applied.

## 4. Synthetic Test Results

Command:

```bash
python -m pytest tests/test_target_labeling.py -q
```

Observed result:

```text
28 passed in 0.61s
```

Tests cover:

- Positive and negative repurchase targets.
- Historical customer eligibility.
- Exact observation-cutoff boundary.
- Exact 60-day endpoint boundary.
- Purchases immediately before temporal boundaries.
- Purchases beyond the prediction horizon.
- Customers without historical purchases.
- Multiple invoice lines per purchase.
- Repeated customer snapshots.
- Missing Customer IDs.
- Incomplete future coverage.
- Exact future coverage boundary.
- Duplicate observation-date rejection.
- Monthly observation schedule.
- Chronological partition assignment.
- Target schema and unique snapshot keys.

Result: PASSED.

## 5. Real-Dataset Validation

Observation schedule:

April 1, 2010 through October 1, 2011.

Number of monthly snapshots: 19.

Dataset coverage endpoint used:

`2011-12-09 12:50:00`

This endpoint is the maximum observed timestamp
from the overlap-adjusted original dataset.

### Overall Results

| Metric | Value |
|---|---:|
| Customer-snapshot samples | 77,165 |
| Positive targets | 25,531 |
| Negative targets | 51,634 |
| Positive target rate | 33.09% |
| Observation dates represented | 19 |

Validation:

25,531 + 51,634 = 77,165.

Result: PASSED.

These counts represent customer-snapshot samples,
not distinct customers or unique invoices.

## 6. Results by Observation Date

| ObservationDate | Samples | Positive | Negative | Positive % |
|---|---:|---:|---:|---:|
| 2010-04-01 | 2,155 | 1,014 | 1,141 | 47.05 |
| 2010-05-01 | 2,449 | 1,103 | 1,346 | 45.04 |
| 2010-06-01 | 2,703 | 1,121 | 1,582 | 41.47 |
| 2010-07-01 | 2,973 | 1,126 | 1,847 | 37.87 |
| 2010-08-01 | 3,159 | 1,267 | 1,892 | 40.11 |
| 2010-09-01 | 3,321 | 1,532 | 1,789 | 46.13 |
| 2010-10-01 | 3,564 | 1,727 | 1,837 | 48.46 |
| 2010-11-01 | 3,941 | 1,566 | 2,375 | 39.74 |
| 2010-12-01 | 4,266 | 1,132 | 3,134 | 26.54 |
| 2011-01-01 | 4,342 | 1,062 | 3,280 | 24.46 |
| 2011-02-01 | 4,413 | 1,160 | 3,253 | 26.29 |
| 2011-03-01 | 4,537 | 1,241 | 3,296 | 27.35 |
| 2011-04-01 | 4,716 | 1,312 | 3,404 | 27.82 |
| 2011-05-01 | 4,822 | 1,403 | 3,419 | 29.10 |
| 2011-06-01 | 4,933 | 1,354 | 3,579 | 27.45 |
| 2011-07-01 | 5,041 | 1,268 | 3,773 | 25.15 |
| 2011-08-01 | 5,143 | 1,458 | 3,685 | 28.35 |
| 2011-09-01 | 5,249 | 1,710 | 3,539 | 32.58 |
| 2011-10-01 | 5,438 | 1,975 | 3,463 | 36.32 |

All 19 observation dates produced eligible
customer-snapshot samples.

Result: PASSED.

## 7. Chronological Partition Results

| Partition | Samples | Positive | Negative | Distinct customers | Snapshots | Positive % |
|---|---:|---:|---:|---:|---:|---:|
| Train | 32,873 | 12,650 | 20,223 | 4,342 | 10 | 38.48 |
| Embargo | 18,924 | 5,023 | 13,901 | 5,041 | 4 | 26.54 |
| Validation | 9,538 | 2,715 | 6,823 | 4,822 | 2 | 28.47 |
| Test | 15,830 | 5,143 | 10,687 | 5,438 | 3 | 32.49 |
| **Total** | **77,165** | **25,531** | **51,634** | — | **19** | **33.09** |

Embargo snapshots are generated for audit
purposes but excluded from initial model fitting,
validation, and testing.

Distinct customer counts are calculated within
each partition and must not be added together,
because customers may appear across partitions.

### Partition Interpretation

The positive-class percentage varies by period.

This distribution shift should be investigated
during model development and evaluation.

The proposed chronological partitions have
non-empty populations and both target classes.

Final modeling decisions remain subject to
feature-label integration and evaluation.

## 8. Real-Dataset Consistency Checks

| Check | Result |
|---|---|
| Unique customer-snapshot keys | PASSED |
| Targets restricted to 0 or 1 | PASSED |
| Positive and negative counts reconcile | PASSED |
| All 19 observation dates represented | PASSED |

No individual customer identifiers were
printed or committed as evidence.

## 9. Manual-Entry Investigation

The merged cleaning policy provisionally
retains eligible `M` manual entries.

### Manual Entry Audit

| Metric | Count |
|---|---:|
| Eligible `M` lines | 691 |
| Customer-invoice groups containing `M` | 620 |
| Distinct customers with `M` | 438 |
| Manual-only customer-invoice groups | 178 |

### Sensitivity Analysis

Two scenarios were compared:

**Baseline:** Preserve all eligible `M` entries.

**Diagnostic:** Exclude `M` entries in memory
before target generation.

| Metric | Baseline | Diagnostic |
|---|---:|---:|
| Customer-snapshot samples | 77,165 | 76,944 |
| Positive labels | 25,531 | 25,497 |

Additional findings:

| Measure | Count |
|---|---:|
| Customer-snapshot samples removed | 221 |
| Customer-snapshot samples added | 0 |
| Shared customer-snapshot pairs | 76,944 |
| Shared labels changed | 23 |
| Positive to negative changes | 23 |
| Negative to positive changes | 0 |

The difference of 34 positive labels includes
23 changed labels among shared snapshots and
11 positive labels belonging to removed snapshots.

Removing `M` entries changes both historical
eligibility and the future repurchase target.

This is a diagnostic comparison only.

No permanent modification to the cleaning
policy was made.

### Pending Decision

The business meaning of eligible `M` entries
requires joint review with Aymane.

The initial baseline retains them.

## 10. Reproducibility

Run synthetic tests:

```bash
python -m pytest tests/test_target_labeling.py -q
```

The real-dataset validation uses:

- `remove_cross_year_overlap()`
- `filter_valid_purchases()`
- `monthly_observation_schedule()`
- `generate_target_labels()`

Workflow:

1. Load both original Excel worksheets.
2. Remove the verified cross-year overlap.
3. Apply merged qualifying-purchase filtering.
4. Generate the 19 monthly observation dates.
5. Use the latest recorded source transaction
   timestamp as a provisional coverage endpoint.
6. Generate 60-day repurchase labels.
7. Compute aggregate target and partition
   statistics.
8. Verify snapshot uniqueness and count
   reconciliation.

No raw customer-level target file was written.

The original source workbook was not modified.

## 11. Limitations

- The source's latest recorded timestamp is
  treated as a provisional coverage endpoint.
- Transaction collection completeness cannot
  be established solely from the final timestamp.
- Eligible `M` manual entries require additional
  business-semantic review.
- The agreed half-open temporal convention
  differs from the older prediction-design draft.
- Shared configuration does not yet contain
  all observation dates and partition boundaries.
- Repeated customer appearances across snapshots
  require careful evaluation interpretation.
- Feature-label integration has not yet occurred.

## 12. Review Status

Status: VALIDATED — pending joint review.

The Phase 4B target-labeling module passed
28 synthetic tests and real-dataset aggregate
validation.

The baseline target dataset contains
77,165 eligible customer-snapshot samples.

The target-labeling implementation remains
on `feat/temporal-target-labeling` until
reviewed and approved for integration.
