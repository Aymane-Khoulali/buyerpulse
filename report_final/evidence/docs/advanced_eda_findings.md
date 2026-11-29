# BuyerPulse — Advanced Exploratory Data Analysis

**Dataset:** UCI Online Retail II
**Status:** Exploratory findings — preprocessing implementation pending
**Analysis notebook:** `notebooks/03_distribution_analysis.ipynb`

## 1. Objective

Extend the initial data-quality audit with statistical distribution analysis to guide preprocessing, customer-level feature engineering, and model evaluation.

All analyses use either the original raw dataset or explicitly identified exploratory subsets. The finalized cleaning pipeline is not yet integrated.

## 2. Numerical Distributions

### Quantity

- Raw mean: 9.94 units.
- Raw median: 3 units.
- Raw skewness: +3.996.
- Negative-quantity rows: 22,950.
- Minimum and maximum: −80,995 and +80,995.

Most invoice lines contain relatively small quantities, while extreme observations strongly influence the distribution.

### Unit Price

- Raw mean: £4.65.
- Median: £2.10.
- Raw skewness: −69.165.
- Positive-price skewness: +173.952.
- Positive prices restricted to P99: skewness +2.017.

Five extreme negative-price accounting records substantially influence raw skewness. Positive prices exhibit a strong upper tail.

### Transaction-Line Value

Transaction-line value is calculated as `Quantity × Price`.

- Raw median: £9.90.
- Raw mean: £18.07.
- Raw skewness: −12.442.
- Positive paid-line median: £9.96.
- Positive paid-line mean: £20.13.
- Positive paid-line skewness: +612.105.

Extreme monetary transactions require contextual investigation before constructing customer spending features.

## 3. Reversal and Accounting-Adjustment Investigation

Two substantial positive transactions have matching negative entries involving the same customer, product, unit price, and opposite quantity:

- A £168,469.60 transaction followed by a corresponding negative entry 12 minutes later.
- A £77,183.60 transaction followed by a corresponding negative entry 16 minutes later.

A third £38,970.00 transaction has a potential reversal through a manual adjustment three minutes later, although the stock codes differ.

Other exceptional records include marketplace fees, bank charges, manual entries, and bad-debt adjustments.

These findings motivate distinguishing gross purchases, returns, accounting adjustments, and net customer spending.

The final matching and treatment rules remain provisional.

## 4. Geographic Distribution

The raw dataset contains 43 country categories.

The United Kingdom accounts for 981,330 transaction lines, or 91.94% of the raw dataset.

Among 5,942 distinct identified customer IDs, 5,410 appear in UK transactions.

Country consistency analysis identified:

- 5,929 customer IDs associated with one country.
- 13 customer IDs associated with two countries.

Geographic imbalance may affect model generalization. Country may be investigated as a candidate predictive feature using only information available at each observation cutoff.

## 5. Temporal Distribution

Monthly transaction activity is particularly high in October and November of both 2010 and 2011.

November 2011 has the highest raw monthly volume, with 84,711 invoice lines.

The verified worksheet overlap affects December 2010:

| Measure | Transaction lines |
|---|---:|
| Raw December 2010 | 65,004 |
| Overlap-corrected December 2010 | 42,481 |
| Redundant lines | 22,523 |

Removing the overlap reduces December 2010's raw line count by approximately 34.65%.

December 2011 is incomplete because the dataset ends on December 9, 2011.

Potential seasonal patterns require validation using cleaned purchase activity.

## 6. Customer Purchase Frequency

Using overlap-corrected data and preliminary candidate-purchase rules:

- Customers with candidate purchases: 5,878.
- Customer-invoice associations: 36,969.
- Mean invoice frequency: 6.29.
- Median invoice frequency: 3.
- Maximum invoice frequency: 398.
- Customers with at least two candidate invoices: 4,255 (72.39%).

The 588 most active customers account for 46.98% of candidate customer-invoice associations.

These findings indicate substantial variation in historical purchase frequency.

The 72.39% figure is not the positive-class proportion for the future 60-day prediction target.

## 7. Customer Monetary Behavior

Exploratory customer-level gross monetary aggregates show:

| Feature | Median | Mean | Original skewness | Log1p skewness |
|---|---:|---:|---:|---:|
| Total gross spending | £869.80 | £2,965.56 | 25.048 | 0.266 |
| Average order value | £280.99 | £386.88 | 57.120 | 0.054 |

Logarithmic transformations substantially reduce distributional skewness and are worth evaluating during model development.

The aggregates remain provisional because return matching and accounting-adjustment policies have not yet been finalized.

## 8. Implications for Feature Engineering

Candidate customer-level features include:

- Purchase recency.
- Historical invoice frequency.
- Total qualifying purchase value.
- Average order value.
- Recent purchasing activity.
- Average interval between purchases.
- Product diversity.
- Potential geographic features.

Monetary transformations, scaling, and outlier-handling strategies will be evaluated empirically rather than assumed to improve performance.

All future predictive features must respect historical observation cutoffs.

## 9. Limitations

- Cleaning implementation is still in progress.
- Candidate purchase eligibility rules are provisional.
- Some monetary entries may represent accounting adjustments or reversals.
- Full-history customer aggregates are exploratory and must not be used directly in time-aware training.
- Geographic and seasonal conclusions require validation after cleaning.
- No classification model results are reported in this phase.

## 10. Reproducible Artifacts

**Notebook:** `notebooks/03_distribution_analysis.ipynb`

**Figures:** `reports/figures/eda/`

**Exported tables:**

- `reports/tables/price_distribution_comparison.csv`
- `reports/tables/monthly_activity_comparison.csv`
- `reports/tables/customer_frequency_summary.csv`
- `reports/tables/customer_monetary_summary.csv`

## 11. Next Steps

1. Review and integrate the validated cleaning pipeline.
2. Recompute selected distributions on cleaned purchases.
3. Build time-aware customer features and 60-day labels.
4. Compare feature transformations using chronological validation.
5. Train and evaluate the planned classification models.
