# BuyerPulse — Cleaning Audit Results

## Dataset

Source: UCI Online Retail II

Original transaction rows: 1,067,371

Worksheets:
- Year 2009-2010
- Year 2010-2011

## Cross-Year Overlap Removal

- Original rows: 1,067,371
- Redundant overlap removed: 22,523
- Rows after overlap removal: 1,044,848

The verified December 1–9, 2010 overlap was removed
from the second worksheet only.

Records from the first worksheet were preserved.

Within-year exact duplicates were not removed.

Validation: PASSED

## Valid Purchase Audit

The purchase eligibility policy requires:

1. A non-missing Customer ID.
2. A non-missing and non-blank invoice identifier.
3. An invoice identifier not beginning with `C`.
4. A strictly positive quantity.
5. A strictly positive price.
6. A StockCode other than `BANK CHARGES`.

Manual `M` entries remain eligible when they satisfy
the other conditions, pending semantic investigation.

### Verified Audit Counts

| Metric | Count |
|---|---:|
| Total rows | 1,044,848 |
| Missing invoice | 0 |
| Missing Customer ID | 235,287 |
| Canceled invoice | 19,165 |
| Non-positive quantity | 22,557 |
| Non-positive price | 6,029 |
| Missing description | 4,275 |
| Total BANK CHARGES lines | 100 |
| Newly excluded BANK CHARGES lines | 31 |
| Invalid purchase lines | 253,834 |
| Valid purchase lines | 791,014 |

## Bank-Charge Investigation

The previous cleaning policy produced
791,045 qualifying paid purchase lines.

A subsequent independent investigation identified
31 otherwise qualifying lines with StockCode
`BANK CHARGES`.

These lines represent accounting charges rather
than genuine customer purchases and are now excluded.

### Investigation Findings

- Previously qualifying BANK CHARGES lines: 31
- Customer-invoice groups affected: 30
- Groups containing only bank-charge qualifying lines: 30
- Distinct customers affected: 19

These group-level findings were reported by Aymane
during independent review.

### Audit Interpretation

The dataset contains 100 BANK CHARGES transaction
lines after cross-year overlap removal.

Only 31 of these lines would otherwise qualify
as valid paid purchases.

The remaining 69 were already excluded by at least
one of the original purchase eligibility rules.

Consequently, the updated policy introduces
31 additional exclusions, not 100.

Previous qualifying lines: 791,045

Additional bank-charge exclusions: 31

Updated qualifying lines: 791,014

This difference was independently reproduced using
the complete updated cleaning pipeline.

## Validation

### Count Reconciliation

791,014 + 253,834 = 1,044,848

Result: PASSED

### Bank-Charge Reconciliation

791,045 - 31 = 791,014

Result: PASSED

### Filtering Consistency

The number of rows returned by
`filter_valid_purchases()` matches the
`valid_purchase_rows` audit count.

Result: PASSED

## Interpretation

Approximately 75.71% of transaction lines remaining
after cross-year overlap removal qualify as valid
paid purchases under the updated policy.

Approximately 24.29% do not qualify.

Individual anomaly counts overlap and must not
be added together to calculate excluded rows.

Missing descriptions are audited but do not
automatically invalidate paid purchases.

The audit counts represent transaction lines,
not unique invoices, purchase events, or customers.

## Implementation

Functions:
- `identify_valid_purchases()`
- `calculate_cleaning_audit()`
- `remove_cross_year_overlap()`
- `filter_valid_purchases()`

Source: `src/cleaning.py`

Tests: `tests/test_cleaning.py`

## Full Cleaning Pipeline Validation

The complete cleaning pipeline was validated
against the original UCI Online Retail II dataset.

### Execution Order

1. Load both original Excel worksheets.
2. Remove the verified December 2010 cross-year overlap.
3. Calculate cleaning audit statistics.
4. Filter qualifying paid purchase lines.
5. Verify filtering and audit reconciliation.

### Verified Results

| Stage | Transaction Rows |
|---|---:|
| Original dataset | 1,067,371 |
| Cross-year overlap removed | 22,523 |
| Remaining after overlap removal | 1,044,848 |
| Invalid purchase lines excluded | 253,834 |
| Final valid paid purchase lines | 791,014 |

### Validation Checks

- Cross-year overlap count: PASSED
- Additional bank-charge exclusions (31): PASSED
- Final valid purchase count (791,014): PASSED
- Audit count reconciliation: PASSED
- Filtered DataFrame and audit consistency: PASSED
- Original cleaning tests: 20 PASSED
- Additional bank-charge tests: 5 PASSED
- Total automated tests: 25 PASSED

### Reproduction

Run the automated tests from the repository root:

```bash
python -m pytest tests/test_cleaning.py -q
```

For the real-dataset audit, load the original
Excel worksheets and execute:

1. `remove_cross_year_overlap(first, second)`
2. `calculate_cleaning_audit(combined)`
3. `filter_valid_purchases(combined)`

The expected outputs are:

- `cross_year_overlap_removed`: 22,523
- `bank_charge_rows`: 100
- `excluded_bank_charge_rows`: 31
- `invalid_rows`: 253,834
- `valid_purchase_rows`: 791,014

All processing was performed in memory.

The original Excel workbook was not modified.

## Review Status

Status: VALIDATED — awaiting final PR review.

The non-missing/non-blank invoice rule and preservation
of within-year exact duplicates were jointly approved.

The BANK CHARGES exclusion was implemented following
Aymane's investigation and validated against the
complete dataset.

Manual `M` entries remain in the baseline pending
downstream investigation.

The updated implementation has not yet been merged
into `main`.
