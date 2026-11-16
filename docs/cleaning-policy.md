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
2. Invoice does not begin with "C".
3. Quantity is strictly greater than zero.
4. Price is strictly greater than zero.
5. Invoice identifier is present and non-blank.

All five conditions must be satisfied.

### Additional Invoice Validation

The fifth condition was introduced during unit testing.

A missing or blank invoice identifier cannot reliably
identify an individual order, even when the customer,
quantity, and price are otherwise valid.

This condition is currently PROPOSED and requires
joint approval before merging.

The original four-condition policy remains the
agreed baseline until review.

### Missing Description Handling

Missing product descriptions alone do not disqualify
otherwise valid paid purchase lines.


## 4. Missing Values

### Customer ID

Rows with missing Customer IDs are excluded from the
customer-level purchase dataset.

Reason: BuyerPulse requires identifiable customers
to construct purchasing histories and labels.

### Description

Missing descriptions are recorded in the audit.

A missing description alone does not invalidate a
transaction when all paid-purchase conditions are met.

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

Expected rows after this operation: 1,044,848.

This operation must be implemented separately and
produce an auditable removal count.

## 8. Within-Year Duplicates

Do not automatically remove exact duplicates within
the same worksheet.

Any additional deduplication policy requires review
and agreement before implementation.

## 9. Audit Requirements

The cleaning pipeline must record:

- Original transaction count
- Cross-year overlap removal count
- Missing Customer ID count
- Canceled invoice count
- Non-positive quantity count
- Non-positive price count
- Missing description count
- Total unique excluded rows
- Final qualifying purchase-line count

Individual exclusion categories may overlap.

Their counts must not be added together to calculate
the total number of excluded rows.

## 10. Validation Requirements

Automated tests must cover:

- Valid paid purchases
- Missing Customer IDs
- Canceled invoices
- Negative and zero quantities
- Negative and zero prices
- Mixed paid/free invoices
- Zero-price-only invoices
- Missing descriptions
- Cross-year overlap removal
- Preservation of within-year duplicates
- Audit count consistency

## 11. Review Status

Status: PROPOSED — awaiting joint review.

The cleaning policy must be reviewed with Aymane
before merging the implementation into main.
