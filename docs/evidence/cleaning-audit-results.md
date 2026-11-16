
# BuyerPulse — Cleaning Audit Results

## Dataset

Source: UCI Online Retail II

Original transaction rows: 1,067,371

## Cross-Year Overlap Removal

- Original rows: 1,067,371
- Redundant overlap removed: 22,523
- Rows after overlap removal: 1,044,848

Validation: PASSED

## Valid Purchase Audit

| Metric | Count |
|---|---:|
| Total rows | 1,044,848 |
| Missing invoice | 0 |
| Missing Customer ID | 235,287 |
| Canceled invoice | 19,165 |
| Non-positive quantity | 22,557 |
| Non-positive price | 6,029 |
| Missing description | 4,275 |
| Invalid purchase lines | 253,803 |
| Valid purchase lines | 791,045 |

## Validation

791,045 + 253,803 = 1,044,848

Result: PASSED

## Interpretation

Approximately 75.71% of transaction lines remaining
after cross-year overlap removal qualify as valid
paid purchases under the current proposed policy.

Approximately 24.29% do not qualify.

Individual anomaly counts overlap and must not
be added to calculate the total excluded rows.

Missing descriptions are audited but do not
automatically invalidate paid purchases.

These counts represent transaction lines,
not unique invoices or customers.

## Implementation

Functions:
- identify_valid_purchases()
- calculate_cleaning_audit()
- remove_cross_year_overlap()

Source: src/cleaning.py

Tests: tests/test_cleaning.py

Status: Validated locally; pending joint PR review.
