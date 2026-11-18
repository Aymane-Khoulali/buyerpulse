# BuyerPulse — Purchase-Event Aggregation Validation

## Objective

Convert qualifying paid transaction lines into distinct customer-invoice purchase events for historical feature engineering.

## Source and Cleaning Policy

Source: UCI Online Retail II.

The input uses BuyerPulse's validated cleaning pipeline, including cross-year overlap correction and BANK CHARGES exclusion.

Eligible M manual entries remain provisionally included pending semantic review.

## Purchase-Event Definition

One purchase event is identified by:

- Customer ID
- Invoice

All qualifying lines belonging to the same customer-invoice pair are aggregated.

Repeated transaction lines are preserved rather than automatically deduplicated.

Event monetary value is calculated as the sum of Quantity multiplied by Price.

## Invoice Timestamp Investigation

The real dataset contains 64 customer-invoice groups with more than one timestamp.

Findings:

- All 64 groups contain exactly two distinct timestamps.
- Median difference: 1 minute.
- Maximum difference: 2 minutes.
- Groups spanning multiple calendar dates: 0.

## Timestamp Policy

Use the earliest timestamp of each customer-invoice group.

Different timestamps are accepted only when:

1. They occur on the same calendar date.
2. Their maximum difference does not exceed two minutes.

Larger differences or cross-date discrepancies trigger a validation error.

This rule is based on the observed dataset and must be reassessed if the source data changes.

## Independent Real-Dataset Validation

| Metric | Result |
|---|---:|
| Original transaction lines | 1,067,371 |
| Cross-year overlap removed | 22,523 |
| Qualifying transaction lines | 791,014 |
| Distinct purchase events | 36,939 |
| Distinct purchasing customers | 5,878 |
| Aggregated transaction lines | 791,014 |
| Gross qualifying purchase value | £17,431,101.18 |

## Validation Assertions

- All 791,014 qualifying lines are represented in aggregated events.
- Customer-invoice keys are unique.
- Purchase-event timestamps are non-missing.
- Verified timestamp discrepancies satisfy the two-minute same-day policy.
- Input data is not modified.

## Automated Tests

The purchase-event aggregation module passed 11 unit tests.

## Limitations

Gross qualifying purchase value does not necessarily represent net realized revenue.

The current cleaning policy provisionally retains eligible manual M entries.

Historical feature construction must use only purchase events available before each observation cutoff.

## Status

Purchase-event aggregation validated against the full cleaned dataset.

Historical RFM feature engineering remains pending.
