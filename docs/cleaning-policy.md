
# BuyerPulse — Data Cleaning Policy

## 1. Objective

Define reproducible rules for identifying valid paid purchase
lines in the UCI Online Retail II dataset.

These cleaned transactions will support customer-level
feature engineering and 60-day repurchase prediction.

## 2. Dataset

Source: UCI Online Retail II

Original rows: 1,067,371

Worksheets:
- Year 2009-2010
- Year 2010-2011

## 3. Valid Purchase Definition

A transaction line qualifies as a paid purchase when:

1. Customer ID is not missing.
2. Invoice identifier is present and non-blank.
3. Invoice does not begin with "C".
4. Quantity is strictly greater than zero.
5. Price is strictly greater than zero.
6. StockCode is not `BANK CHARGES`.

All six conditions must be satisfied.

### Invoice Identifier Validation

Invoice identifiers must be present and non-blank.

A missing or blank invoice identifier cannot reliably
identify an individual order, even when the customer,
quantity, and price are otherwise valid.

Decision: APPROVED jointly during cleaning review.

### Bank-Charge Exclusion

Transaction lines with StockCode `BANK CHARGES`
are excluded from qualifying purchases.

These entries represent accounting charges rather
than genuine customer purchases.

Bank-charge-only invoices must not create
qualifying purchase events.

For invoices containing both normal paid products
and bank charges, qualifying paid product lines
are preserved while bank-charge lines are excluded.

The implementation also recognizes surrounding
whitespace and capitalization differences in
the bank-charge StockCode.

### Manual Entries (`M`)

Manual entries with StockCode `M` remain eligible
when they satisfy the six purchase conditions.

Their business semantics remain unresolved.

These entries require downstream investigation
before any additional exclusion policy is adopted.

Do not automatically exclude all `M` entries.

### Missing Description Handling

Missing product descriptions alone do not disqualify
otherwise valid paid purchase lines.

## 4. Missing Values

### Customer ID

Rows with missing Customer IDs are excluded from the
customer-level purchase dataset.

Reason: BuyerPulse requires identifiable customers
to construct purchasing histories and labels.

### Invoice

Missing and blank invoice identifiers are excluded
under the approved purchase eligibility policy.

### Description

Missing descriptions are recorded in the audit.

A missing description alone does not invalidate a
transaction when all purchase conditions are met.

## 5. Cancellations and Returns

Invoices beginning with "C" are excluded.

Rows with zero or negative quantities are excluded,
regardless of the invoice prefix.

These criteria are evaluated independently for auditing.

## 6. Price Anomalies

Rows with zero or negative prices are excluded from
the qualifying paid-purchase dataset.

For invoices containing both paid and free products,
qualifying paid lines are preserved.

Entire invoices are not discarded solely because they
contain zero-price lines.

## 7. Cross-Year Overlap

The two worksheets contain identical transaction
records during December 1–9, 2010.

Verified overlap:
- 22,523 rows in each worksheet
- 22,202 distinct matching record patterns
- 0 unmatched records
- 0 multiplicity differences

Decision:
Keep the overlapping transactions from Year 2009-2010.

Remove the redundant December 1–9, 2010 records
from Year 2010-2011.

Verified rows after this operation: 1,044,848.

This operation is implemented separately and
produces an auditable removal count.

## 8. Within-Year Duplicates

Preserve exact duplicates within the same worksheet.

Do not apply general-purpose `drop_duplicates()`
to transaction records.

The available evidence is insufficient to conclude
that within-year identical rows represent erroneous
duplicate purchases.

Decision: APPROVED jointly during cleaning review.

Any future change requires additional investigation
and explicit agreement.

## 9. Audit Requirements

The cleaning pipeline records:

- Original transaction count
- Cross-year overlap removal count
- Missing invoice identifier count
- Missing Customer ID count
- Canceled invoice count
- Non-positive quantity count
- Non-positive price count
- Missing description count
- Total `BANK CHARGES` line count
- Bank-charge lines excluded specifically by the new rule
- Total unique excluded rows
- Final qualifying purchase-line count

Individual anomaly categories may overlap.

Their counts must not be added together to calculate
the total number of excluded rows.

The number of excluded bank-charge lines represents
records that would otherwise satisfy the purchase
eligibility rules.

## 10. Validation Requirements

Automated tests cover:

- Valid paid purchases
- Missing and blank invoice identifiers
- Missing Customer IDs
- Canceled invoices
- Negative and zero quantities
- Negative and zero prices
- Mixed paid/free invoices
- Zero-price-only invoices
- Missing descriptions
- Cross-year overlap removal
- Preservation of within-year duplicates
- Bank-charge-only invoices
- Mixed invoices containing paid products and bank charges
- Bank-charge StockCode normalization
- Preservation of eligible `M` manual entries
- Bank-charge audit counts and overlapping exclusions
- Audit count consistency

The full real-dataset cleaning pipeline must
also reconcile final purchase and exclusion counts.

## 11. Verified Real-Dataset Results

After removing the verified cross-year overlap:

| Metric | Count |
|---|---:|
| Original transaction lines | 1,067,371 |
| Cross-year overlap removed | 22,523 |
| Rows after overlap removal | 1,044,848 |
| Total BANK CHARGES lines | 100 |
| Newly excluded bank-charge lines | 31 |
| Total invalid purchase lines | 253,834 |
| Final qualifying purchase lines | 791,014 |

The total number of invalid rows includes
overlapping anomalies and is counted without
double-counting individual records.

Reconciliation:

791,014 + 253,834 = 1,044,848.

## 12. Review Status

Status: UPDATED — awaiting final integration review.

The non-missing/non-blank invoice requirement and
within-year duplicate preservation policy have been
jointly approved.

The `BANK CHARGES` exclusion has been implemented
following Aymane's review request and independently
validated against the real dataset.

Manual `M` entries remain eligible in the baseline,
with business-semantic investigation deferred.

Final PR review and merge approval remain pending.
