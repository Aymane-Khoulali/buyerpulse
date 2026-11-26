
# BuyerPulse — Gaussian Mixture Models and Expectation-Maximization

## 1. Objective

Investigate whether Gaussian Mixture Models (GMM) can identify
meaningful customer purchasing patterns from historical
transaction features.

Unlike BuyerPulse's supervised classification experiments,
this experiment performs unsupervised customer segmentation.

The main objectives are:

1. Implement Gaussian Mixture Models.
2. Fit models using Expectation-Maximization (EM).
3. Verify EM convergence and reproducibility.
4. Compare candidate component counts using BIC and AIC.
5. Interpret customer segments using original purchasing units.
6. Identify statistical and business limitations.

No repeat-purchase target labels are used in clustering.

## 2. Dataset and Experimental Protocol

Source dataset:

`data/processed/buyerpulse_training.csv`

The complete chronological training partition contains
32,873 customer-month observations.

However, individual customers appear across multiple months.

To avoid counting multiple monthly observations as separate
customers, the segmentation experiment uses only the latest
training observation date.

### Selected snapshot

| Property | Value |
|---|---|
| Observation date | 2011-01-01 |
| Customer profiles | 4,342 |
| Unique customers | 4,342 |
| Features | 7 |
| Partition | Train only |
| Target labels used | No |
| Validation used | No |
| Embargo used | No |
| Held-out test used | No |

Each selected customer appears exactly once.

The experiment therefore describes customer behavior at a
single historical observation date rather than customer
trajectories across time.

## 3. Input Features

The seven purchasing features are:

1. `recency_days`
2. `frequency`
3. `monetary`
4. `average_order_value`
5. `avg_days_between_orders`
6. `purchase_frequency_30d`
7. `unique_products`

The training feature audit identified strong positive skewness.

### Training partition skewness

| Feature | Skewness |
|---|---:|
| monetary | 23.954117 |
| average_order_value | 11.152608 |
| frequency | 10.326267 |
| purchase_frequency_30d | 9.050875 |
| unique_products | 6.313175 |
| avg_days_between_orders | 2.200304 |
| recency_days | 1.377883 |

All audited feature values were nonnegative.

Structural zeros were present, particularly in:

- `avg_days_between_orders`
- `purchase_frequency_30d`

These observations motivated a transformation before fitting
Gaussian mixture distributions.

## 4. Preprocessing

The preprocessing pipeline applies:

1. `log1p` transformation to all seven features.
2. StandardScaler normalization.
3. GaussianMixture estimation.

The logarithmic transformation reduces the influence of
extremely large purchasing values.

The transformation supports zero values because:

`log1p(0) = 0`

The scaler is fitted exclusively on the selected training
customer profiles.

No preprocessing parameters are learned from validation,
embargo, or held-out test observations.

## 5. Gaussian Mixture Model

A Gaussian Mixture Model represents observations as samples
from a weighted combination of Gaussian distributions.

Each Gaussian component has:

- A mixture weight.
- A mean vector.
- A covariance structure.

Customers receive probabilities of membership in every
component.

The component with the highest posterior probability
determines its hard cluster assignment.

Component identifiers are arbitrary and have no inherent
business meaning.

## 6. Expectation-Maximization

GMM parameters are estimated using the
Expectation-Maximization algorithm.

### E-step

Estimate each observation's posterior probability of
belonging to every Gaussian component.

### M-step

Update the mixture weights, component means, and covariance
parameters using those estimated memberships.

These steps repeat until convergence criteria are satisfied
or the maximum iteration limit is reached.

The implementation uses scikit-learn's GaussianMixture,
which performs EM internally.

EM convergence indicates that the configured stopping
criterion was satisfied. It does not establish global
optimality or business validity.

## 7. Model Configuration

| Parameter | Value |
|---|---|
| covariance_type | full |
| reg_covar | 0.00001 |
| n_init | 3 |
| max_iter | 300 |
| random_state | 42 |
| preprocessing | log1p + StandardScaler |

The covariance regularization term improves numerical
stability.

Three initializations are used per candidate configuration.

The models use full covariance matrices, allowing features
within each Gaussian component to be correlated.

## 8. Initial Three-Component Experiment

An initial GMM with three components was fitted to all
4,342 selected training customer profiles.

### EM results

| Property | Value |
|---|---:|
| Components | 3 |
| Converged | True |
| EM iterations | 10 |
| Final lower bound | 2.678489 |
| BIC | -22365.262517 |
| AIC | -23047.504184 |

### Component sizes

| Component | Customers | Percentage |
|---|---:|---:|
| 0 | 794 | 18.29% |
| 1 | 2,136 | 49.19% |
| 2 | 1,412 | 32.52% |

Mean maximum membership probability: 0.998583.

Median maximum membership probability: 1.000000.

### Initial behavioral profiles

| Component | Median recency | Median frequency | Median monetary |
|---|---:|---:|---:|
| 0 | 19.52 | 8 | 2504.42 |
| 1 | 73.50 | 3 | 990.90 |
| 2 | 144.04 | 1 | 241.02 |

The initial segmentation suggests three broad purchasing
patterns:

- Frequent and recently active customers.
- Moderately active repeat customers.
- Infrequent customers with older purchases.

These are descriptive patterns, not externally validated
customer categories.

## 9. Model Selection Using BIC and AIC

Candidate Gaussian component counts:

2, 3, 4, 5, and 6.

All candidates used the same preprocessing pipeline,
covariance type, regularization, initialization count,
and maximum iteration limit.

Models were fitted exclusively on training customer profiles.

Both Bayesian Information Criterion (BIC) and
Akaike Information Criterion (AIC) were calculated on
the transformed training features.

Lower values are preferred for both criteria.

### Results

| Components | BIC | AIC | Converged | EM iterations | Smallest component |
|---|---:|---:|---|---:|---:|
| 2 | 25845.146566 | 25392.444151 | True | 9 | 2148 |
| 3 | -22365.262517 | -23047.504184 | True | 10 | 794 |
| 4 | -36417.698388 | -37329.479308 | True | 17 | 136 |
| 5 | -44528.441763 | -45669.761936 | True | 16 | 67 |
| 6 | -51506.507895 | -52877.367320 | True | 14 | 67 |

### Selection findings

Six components achieved the minimum BIC and AIC among
the five tested configurations.

All candidates converged.

The smallest component across the candidate fits
contained 67 customers.

Because both BIC and AIC continued improving at the
largest tested component count, this experiment does
not establish that six is globally optimal.

Six components are therefore retained as the
best-scoring candidate within the tested range,
not as a proven optimal segmentation.

## 10. Six-Component EM Results

The six-component model converged successfully.

| Property | Value |
|---|---:|
| Customer profiles | 4,342 |
| Components | 6 |
| Converged | True |
| EM iterations | 14 |
| Final lower bound | 6.137736 |

### Mixture weights

| Component | Mixture weight |
|---|---:|
| 0 | 0.309765 |
| 1 | 0.107181 |
| 2 | 0.177809 |
| 3 | 0.015431 |
| 4 | 0.220307 |
| 5 | 0.169507 |

### Hard assignment sizes

| Component | Customers | Percentage |
|---|---:|---:|
| 0 | 1,345 | 30.98% |
| 1 | 462 | 10.64% |
| 2 | 771 | 17.76% |
| 3 | 67 | 1.54% |
| 4 | 961 | 22.13% |
| 5 | 736 | 16.95% |
| Total | 4,342 | 100.00% |

The smallest component contains 67 customers.

A small component is not automatically invalid, but
it warrants additional interpretation and stability checks.

## 11. Original-Scale Behavioral Profiles

The following medians were computed from the original
purchasing features, before logarithmic transformation
and normalization.

### Recency, frequency, and monetary behavior

| Component | Median recency (days) | Median frequency | Median monetary |
|---|---:|---:|---:|
| 0 | 158.58 | 1 | 241.35 |
| 1 | 78.47 | 3 | 884.96 |
| 2 | 19.46 | 7 | 2392.00 |
| 3 | 23.48 | 1 | 218.10 |
| 4 | 57.38 | 5 | 1810.82 |
| 5 | 89.33 | 2 | 543.73 |

### Additional purchasing characteristics

| Component | Median order value | Median days between orders | Median purchases in 30 days | Median unique products |
|---|---:|---:|---:|---:|
| 0 | 241.35 | 0.00 | 0 | 17 |
| 1 | 291.20 | 78.22 | 0 | 46 |
| 2 | 322.29 | 34.19 | 1 | 92 |
| 3 | 218.10 | 0.00 | 1 | 17 |
| 4 | 309.53 | 49.72 | 0 | 78 |
| 5 | 271.86 | 88.82 | 0 | 30 |

### Tentative segment descriptions

**Component 0 — One-time inactive purchasers**

One recorded purchase, low historical spending,
and comparatively long time since the last transaction.

**Component 1 — Occasional repeat purchasers**

Approximately three historical purchases,
moderate spending, and no purchase in the last 30 days.

**Component 2 — Active frequent purchasers**

Higher purchase frequency, larger historical monetary
value, greater product variety, and recent activity.

**Component 3 — Recent first-time purchasers**

One recorded purchase and recent activity.
This is the smallest component.

**Component 4 — Established repeat purchasers**

Several historical purchases, relatively high monetary
value, and moderate recency.

**Component 5 — Infrequent repeat purchasers**

Approximately two purchases, lower overall spending
than more established repeat customers, and less
recent purchasing activity.

All labels describe observed purchasing patterns only.

No causal, demographic, loyalty, or future behavioral
claims are established by this clustering experiment.

## 12. Membership Confidence

Maximum posterior membership probabilities were examined
for each customer.

| Component | Mean maximum probability | Median maximum probability |
|---|---:|---:|
| 0 | 1.000000 | 1.000000 |
| 1 | 0.997187 | 0.999833 |
| 2 | 0.999748 | 1.000000 |
| 3 | 1.000000 | 1.000000 |
| 4 | 0.996696 | 0.999992 |
| 5 | 1.000000 | 1.000000 |

Only nine customers had a maximum posterior
membership probability below 0.8.

Only one customer had a maximum posterior
membership probability below 0.6.

These results indicate confident assignments under
the fitted model.

However, high posterior probabilities do not independently
establish cluster stability, separation under alternative
feature representations, or business usefulness.

## 13. Structural Zero Analysis

The input features contain discrete values and
deterministic relationships.

The six-component model reflects these properties.

### Structural patterns by component

| Component | Single-purchase customers | Zero purchases in last 30 days | Zero days-between-orders feature |
|---|---:|---:|---:|
| 0 | 100.00% | 100.00% | 100.00% |
| 1 | 0.00% | 100.00% | 0.00% |
| 2 | 0.00% | 1.17% | 0.00% |
| 3 | 100.00% | 0.00% | 100.00% |
| 4 | 0.00% | 100.00% | 0.00% |
| 5 | 0.00% | 100.00% | 0.00% |

### Interpretation

Components 0 and 3 contain only customers with
one recorded purchase.

Both groups have a zero value for the interval
between orders.

However:

- Component 0 has no purchase in the last 30 days.
- Component 3 has a recent purchase.

Components 1, 4, and 5 are entirely composed of
customers with zero purchases in the last 30 days,
but differ in other purchasing features.

These patterns suggest that GMM is partly identifying
structural distinctions already encoded in the features.

The unusual posterior certainty and strongly improving
information criteria should be interpreted in this context.

In particular, Gaussian density fitting can exploit
narrow concentrations around discrete and structural-zero
patterns even when those distributions are not well
described by continuous Gaussian components.

## 14. Automated Verification

Implementation:

- `src/gmm_model.py`
- `tests/test_gmm.py`

Implementation commit: `ed8bfa2`

Automated verification:

- 39 dedicated GMM tests passed.
- 451 complete BuyerPulse tests passed.
- Pipeline configuration verified.
- Regularization input validation verified.
- Latest training snapshot selection verified.
- One profile per customer verified.
- Missing and invalid feature validation verified.
- EM convergence verified on synthetic data.
- Component membership probabilities verified.
- Training-only logarithmic transformation and
  standardization verified.
- Embargo, validation, and held-out test isolation verified.
- Target label exclusion verified.
- Reproducibility verified.
- Input dataset immutability verified.

The real training dataset experiment also verified
convergence and valid component probabilities.

## 15. Scientific Limitations

The experiment has several limitations:

1. The selected snapshot represents a single date rather
   than the full trajectory of each customer.

2. A Gaussian mixture may be misspecified for discrete
   purchasing counts and structural-zero patterns.

3. Several input features are correlated or derived
   from related purchasing information.

4. All seven features receive similar standardized
   scales, but equal scaling does not guarantee equal
   business importance.

5. The tested component range was limited to two through
   six components.

6. Both information criteria were still decreasing at
   the upper boundary of the tested range.

7. Component labels are arbitrary and are not aligned
   across independently fitted GMM configurations.

8. High assignment confidence does not establish
   cluster stability or commercial usefulness.

9. No bootstrap stability analysis was performed.

10. No alternative covariance structures or feature
    subsets were systematically compared.

11. No external customer-segmentation ground truth
    was available.

12. No held-out predictive evaluation was performed.

13. BIC and AIC values are likelihood-based model
    selection criteria, not classification performance
    metrics.

These limitations prevent interpreting the resulting
components as validated customer types.

## 16. Relationship to Supervised BuyerPulse Models

GMM is an unsupervised segmentation method.

It is not directly comparable with the supervised
classification models using Average Precision.

Therefore, GMM is excluded from the supervised
validation leaderboard.

The current leading supervised validation model
remains chronological stacking, with Average
Precision approximately 0.667131.

A possible future extension would investigate whether
GMM-derived features improve supervised predictions,
but this was not tested in this experiment.

Any such extension would require leakage-safe feature
construction and separate evaluation.

## 17. Conclusion

Gaussian Mixture Models were successfully implemented
for BuyerPulse customer segmentation.

The EM algorithm converged for all tested
configurations.

The six-component model achieved the lowest BIC
and AIC among component counts two through six.

The experiment identified several interpretable
purchasing patterns, including frequent purchasers,
infrequent repeat customers, and recent first-time
customers.

However, structural-zero patterns contributed
substantially to the observed segmentation.

Consequently, the six-component solution should be
considered an exploratory training-data segmentation,
not a definitive optimal business segmentation.

The experiment demonstrates practical implementation
and interpretation of GMM, EM, BIC, AIC, probabilistic
memberships, and covariance regularization.

No target labels, validation observations, embargo
observations, or held-out test observations were used
to fit or select the clustering models.

## 18. Next Steps

1. Commit this experiment report.
2. Complete the Phase 8B pull request.
3. Review the consolidated model comparison.
4. Proceed to the final supervised model-selection
   and held-out evaluation protocol in Phase 9.
