
# BuyerPulse — Temporal Target Labeling Methodology

## 1. Objective

Construct a reproducible, leakage-safe binary
classification target indicating whether an existing
customer makes another qualifying purchase within
the next 60 days.

This workstream implements Phase 4B of BuyerPulse:
Temporal Target Labeling.

The implementation is maintained independently from
historical feature engineering.

## 2. Prediction Unit

Each prediction corresponds to a unique pair:

`(Customer ID, ObservationDate)`

Shared interface:

| Component | Column |
|---|---|
| Customer identifier | `Customer ID` |
| Observation cutoff | `ObservationDate` |
| Purchase identifier | `(Customer ID, Invoice)` |
| Purchase timestamp | `InvoiceDate` |
| Binary target | `repeat_purchase_60d` |
| Chronological split | `partition` |

A customer may appear in multiple snapshots,
representing different points in their history.

Duplicate customer-snapshot keys are not permitted.

## 3. Data Source and Purchase Eligibility

Source: UCI Online Retail II.

The labeling module consumes transactions produced
by the merged BuyerPulse cleaning pipeline.

Preparation sequence:

1. Load both original Excel worksheets.
2. Remove the verified cross-year overlap using
   `remove_cross_year_overlap()`.
3. Select qualifying purchases using
   `filter_valid_purchases()`.
4. Generate customer-snapshot labels.

The agreed cleaning policy:

- Requires non-missing Customer IDs.
- Requires non-missing, non-blank invoice identifiers.
- Excludes canceled invoices.
- Requires positive quantities and prices.
- Excludes `BANK CHARGES`.
- Preserves within-year exact duplicates.
- Provisionally retains eligible `M` manual entries.

The target-labeling module must not introduce
competing transaction-cleaning rules.

The purchase-event policy can be revised upstream
without rewriting the temporal labeling algorithm.

## 4. Observation Cutoff Convention

All observation dates represent midnight at the
beginning of their respective calendar dates.

The historical and future windows are disjoint.

### Historical Eligibility

Historical transactions satisfy:

`InvoiceDate < ObservationDate`

A customer is eligible when at least one qualifying
purchase occurred strictly before the cutoff.

A purchase occurring exactly at midnight on the
observation date does not establish historical
eligibility for that snapshot.

### Future Repurchase Window

The future window is:

`[ObservationDate, ObservationDate + 60 days)`

A qualifying future purchase must satisfy:

`ObservationDate <= InvoiceDate`

and:

`InvoiceDate < ObservationDate + 60 days`

Therefore:

- Purchases exactly at the cutoff are included
  in the future window.
- Purchases immediately before the cutoff belong
  to historical activity.
- Purchases immediately before the 60-day endpoint
  are included.
- Purchases exactly at the 60-day endpoint are
  excluded.
- Purchases after the endpoint are excluded.

This is the revised shared convention agreed
between the feature-engineering and target-labeling
workstreams.

It supersedes the earlier draft wording in
`docs/prediction_design.md` that described the
cutoff as exclusive and the horizon endpoint
as inclusive.

The shared prediction-design document should be
synchronized during integration review.

## 5. Target Definition

For an eligible customer c and observation date t,
the binary target is:

`repeat_purchase_60d(c, t) = 1`

if at least one qualifying transaction exists with:

`Customer ID = c`

and:

`t <= InvoiceDate < t + 60 days`

Otherwise:

`repeat_purchase_60d(c, t) = 0`

provided that the complete future observation
window is available.

The target is binary and takes values in `{0, 1}`.

Multiple lines from the same invoice do not
generate multiple customer-snapshot rows.

One qualifying future transaction is sufficient
to assign a positive label.

## 6. Future Coverage Requirement

A snapshot is eligible for labeling only when
its complete 60-day future window is observable.

The implementation accepts an explicit `data_end`
timestamp.

A snapshot is skipped when:

`ObservationDate + 60 days > data_end`

This prevents assigning negative labels to
customers whose future purchasing behavior cannot
be observed across the required horizon.

### Dataset Coverage Assumption

Initial real-dataset validation uses the maximum
recorded `InvoiceDate` from the overlap-adjusted
original transaction dataset.

Observed dataset end:

`2011-12-09 12:50:00`

This provides a provisional temporal coverage
boundary, not independent proof of uninterrupted
transaction collection.

Potential coverage gaps and source completeness
remain limitations to document and investigate.

## 7. Observation Schedule

The initial monthly schedule contains 19 cutoffs.

First observation:

`2010-04-01 00:00:00`

Last observation:

`2011-10-01 00:00:00`

Frequency: calendar month starts.

Prediction horizon: 60 days.

The project requires at least 90 days of dataset
history before the first observation cutoff.

This is a dataset-level historical coverage
requirement, not a requirement that each customer
must have 90 days of purchases.

## 8. Chronological Data Partitions

The project uses chronological partition assignment.

| Partition | Observation dates | Snapshots |
|---|---|---:|
| Training | Apr 2010–Jan 2011 | 10 |
| Embargo | Feb–Mar 2011 | 2 |
| Validation | Apr–May 2011 | 2 |
| Embargo | Jun–Jul 2011 | 2 |
| Testing | Aug–Oct 2011 | 3 |

Total: 19 observation dates.

Embargo snapshots may be generated for auditing,
but must not be included in model training,
validation, or testing.

The chronological separation is designed to
prevent future-label windows from overlapping
subsequent modeling partitions.

Repeated customers across different dates are
expected and must not trigger random row splitting.

## 9. Implementation

Source module:

`src/target_labeling.py`

Public functions:

### `monthly_observation_schedule()`

Produces monthly observation dates at midnight.

Default schedule:

April 2010 through October 2011.

### `assign_temporal_partition()`

Maps each documented observation date into:

- `train`
- `embargo`
- `validation`
- `test`

Observation dates outside the documented
partition schedule are rejected.

### `generate_target_labels()`

Accepts:

- Cleaned qualifying transaction DataFrame.
- Observation-date schedule.
- Explicit dataset coverage endpoint.
- Prediction horizon in days.

Returns:

- `Customer ID`
- `ObservationDate`
- `repeat_purchase_60d`
- `partition`

The generator:

1. Validates required input fields.
2. Validates customer identifiers and timestamps.
3. Rejects duplicate observation dates.
4. Checks future-window coverage.
5. Identifies eligible historical customers.
6. Detects qualifying future activity.
7. Assigns binary repurchase labels.
8. Assigns chronological partitions.
9. Rejects duplicate customer-snapshot keys.

## 10. Temporal Leakage Prevention

The following rules are enforced:

- Customer eligibility uses only transactions
  strictly before the observation cutoff.
- Future activity is used only to construct labels.
- No post-cutoff transaction is used to establish
  historical customer eligibility.
- The 60-day future window is half-open.
- Incomplete future windows are excluded.
- Each customer-snapshot pair is unique.
- Train, validation, and test assignment uses
  documented chronological boundaries.

Historical feature generation remains a separate
module owned by the feature-engineering workstream.

The target-labeling module does not calculate
historical RFM or behavioral features.

## 11. Manual-Entry Sensitivity

Eligible records with StockCode `M` remain
included in the baseline cleaning policy.

Their business semantics have not been
fully resolved.

### Manual-Entry Audit

| Metric | Count |
|---|---:|
| Eligible M transaction lines | 691 |
| Customer-invoice groups containing M | 620 |
| Distinct customers with M | 438 |
| Manual-only customer-invoice groups | 178 |

### Diagnostic Comparison

A temporary in-memory experiment compared:

- Baseline: retain eligible `M` transactions.
- Diagnostic: exclude `M` transactions before
  generating labels.

| Metric | Baseline | Diagnostic |
|---|---:|---:|
| Customer-snapshot samples | 77,165 | 76,944 |
| Positive labels | 25,531 | 25,497 |

Observed differences:

- 221 customer-snapshot samples disappeared.
- 23 shared snapshots changed from positive
  to negative.
- No shared snapshots changed from negative
  to positive.
- No new snapshots appeared in the diagnostic.

These differences reflect both historical
eligibility changes and target-label changes.

Excluding all manual entries remains a diagnostic
scenario, not an approved cleaning policy.

No permanent exclusion of `M` records has been
implemented.

## 12. Testing Strategy

Automated tests are implemented in:

`tests/test_target_labeling.py`

Synthetic test scenarios cover:

- Repeat purchases inside the prediction horizon.
- Customers without repeat purchases.
- Purchases exactly at the observation cutoff.
- Historical eligibility immediately before cutoff.
- Purchases exactly at the 60-day endpoint.
- Purchases immediately before the endpoint.
- Purchases beyond the prediction horizon.
- Customers without qualifying historical activity.
- Multiple invoice lines belonging to one purchase.
- Repeated snapshots for the same customer.
- Missing customer identifiers.
- Insufficient future coverage.
- Exact future coverage boundaries.
- Duplicate observation-date rejection.
- Monthly schedule generation.
- Chronological partition assignments.
- Invalid partition-date rejection.
- Output schema and unique snapshot keys.

Initial synthetic validation:

28 tests passed.

Real-dataset validation additionally checks:

- Unique customer-snapshot keys.
- Binary target values.
- Positive/negative count reconciliation.
- All 19 observation dates represented.

## 13. Reproducibility

Project configuration:

`configs/config.yaml`

The shared configuration currently specifies:

- Target: `repeat_purchase_60d`
- Prediction horizon: 60 days
- Split strategy: chronological

The monthly schedule and partition boundaries
are currently implemented in the labeling module
and documented in the prediction design.

Centralization of these settings into the shared
configuration remains an integration task.

Run tests from the project root:

```bash
python -m pytest tests/test_target_labeling.py -q
```

The real-dataset validation uses the original
locally available Online Retail II workbook.

Raw customer-level target datasets must not
be committed to the public repository.

Aggregate statistics and reproducibility evidence
are recorded separately in:

`docs/evidence/target-labeling-validation.md`

## 14. Limitations and Pending Decisions

The following remain open:

1. Confirm the business meaning of eligible
   `M` manual entries.
2. Jointly approve the final purchase-event
   policy used for modeling.
3. Synchronize the revised half-open boundary
   convention in the shared prediction design.
4. Centralize the observation schedule and
   temporal split settings where appropriate.
5. Validate dataset coverage assumptions.
6. Integrate target labels with historical
   features using the shared keys.

No final model evaluation is claimed by this
methodology document.

## 15. Review Status

Status: IMPLEMENTED — pending final review.

The initial target-labeling implementation
passed 28 synthetic tests and real-dataset
aggregate validation.

The existing baseline purchase policy is
preserved pending the joint manual-entry
decision.

The implementation is intended for review
before merging into `main`.
