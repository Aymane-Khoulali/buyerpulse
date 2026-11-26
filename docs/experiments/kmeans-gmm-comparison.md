
# BuyerPulse — K-Means and Gaussian Mixture Model Comparison

## 1. Objective

Compare two unsupervised customer segmentation methods:

- K-Means clustering.
- Gaussian Mixture Models (GMM) fitted using
  Expectation-Maximization (EM).

The objective is to investigate whether both algorithms
identify similar customer purchasing patterns and to
evaluate the differences between distance-based and
probabilistic clustering.

This experiment is an exploratory extension of BuyerPulse.

The project's primary objective remains supervised
prediction of repeat purchases within 60 days.

Neither clustering algorithm is included in the
supervised Average Precision leaderboard.

## 2. Experimental Dataset

Source:

`data/processed/buyerpulse_training.csv`

The experiment uses the latest training snapshot.

| Property | Value |
|---|---|
| Observation date | 2011-01-01 |
| Customer profiles | 4,342 |
| Unique customers | 4,342 |
| Features | 7 |
| Partition | Training only |
| Target labels used | No |
| Validation used | No |
| Embargo used | No |
| Held-out test used | No |

Each customer contributes exactly one observation.

Both algorithms use the same customers in the same
observation order.

## 3. Shared Feature Preprocessing

The seven features are:

1. recency_days
2. frequency
3. monetary
4. average_order_value
5. avg_days_between_orders
6. purchase_frequency_30d
7. unique_products

Both algorithms use:

1. log1p transformation.
2. StandardScaler normalization.
3. Clustering on the transformed feature space.

All preprocessing parameters are learned exclusively
from the selected training observations.

The log1p transformation reduces the effect of
heavily skewed purchasing features while supporting
zero values.

Identical preprocessing enables a consistent
feature-space comparison.

## 4. K-Means Configuration

Implementation:

`src/kmeans_model.py`

| Parameter | Value |
|---|---|
| Initialization | k-means++ |
| n_init | 10 |
| max_iter | 300 |
| random_state | 42 |
| Candidate cluster counts | 2–6 |

K-Means minimizes within-cluster squared Euclidean
distances in the transformed feature space.

It assigns each customer to one cluster.

The algorithm does not estimate probabilistic
cluster memberships.

## 5. K-Means Model Selection

Candidate cluster counts from two through six were
evaluated using inertia and silhouette scores.

Silhouette was calculated using a reproducible
sample of up to 1,500 training observations per fit.

### Results

| Clusters | Inertia | Silhouette | Iterations | Smallest cluster | Largest cluster |
|---|---:|---:|---:|---:|---:|
| 2 | 19392.249011 | 0.334087 | 11 | 1893 | 2449 |
| 3 | 14617.900001 | 0.348898 | 6 | 763 | 1972 |
| 4 | 12658.646650 | 0.284233 | 11 | 698 | 1463 |
| 5 | 11010.933114 | 0.265095 | 14 | 587 | 1113 |
| 6 | 9863.740292 | 0.271147 | 18 | 326 | 1070 |

The highest sampled silhouette score was obtained
with three clusters:

0.348898.

Inertia decreased as the cluster count increased,
as expected for K-Means.

Three clusters were retained as the best-tested
K-Means configuration under the sampled silhouette
criterion.

This is not evidence of a globally optimal
number of customer segments.

## 6. Three-Cluster K-Means Results

The selected K-Means configuration used:

- Three clusters.
- Ten initializations.
- Random state 42.
- Six iterations in the reported fit.

Final inertia:

14617.900001470824.

### Customer distribution

| Cluster | Customers | Percentage |
|---|---:|---:|
| 0 | 1,972 | 45.42% |
| 1 | 1,607 | 37.01% |
| 2 | 763 | 17.57% |
| Total | 4,342 | 100.00% |

### Original-scale behavioral profiles

| Cluster | Median recency (days) | Median frequency | Median monetary |
|---|---:|---:|---:|
| 0 | 68.41 | 3 | 1159.12 |
| 1 | 150.45 | 1 | 242.13 |
| 2 | 19.38 | 7 | 2408.96 |

### Additional feature medians

| Cluster | Average order value | Days between orders | Purchases in last 30 days | Unique products |
|---|---:|---:|---:|---:|
| 0 | 310.18 | 61.97 | 0 | 55 |
| 1 | 216.30 | 0.00 | 0 | 15 |
| 2 | 329.18 | 34.05 | 1 | 93 |

### Tentative interpretations

**Cluster 0 — Occasional repeat purchasers**

Customers with a moderate number of historical
purchases, moderate spending, and relatively
limited recent purchasing activity.

**Cluster 1 — Infrequent or one-time purchasers**

Customers with low historical purchase frequency,
lower monetary value, and high recency.

**Cluster 2 — Active frequent purchasers**

Customers with frequent purchases, higher monetary
value, relatively recent activity, and greater
product variety.

These names are descriptive and were not validated
against external customer categories.

## 7. Structural Zero Analysis

| Cluster | Single-purchase customers | Zero purchases in last 30 days | Zero days-between-orders feature |
|---|---:|---:|---:|
| 0 | 1.52% | 99.85% | 1.52% |
| 1 | 85.56% | 95.71% | 85.56% |
| 2 | 0.92% | 0.79% | 0.92% |

The infrequent cluster consists mostly of customers
with one recorded purchase.

The active cluster consists almost entirely of
customers with repeat purchasing histories
and recent activity.

These distinctions contribute to the observed
cluster separation.

## 8. GMM Configuration and Previous Results

GMM was previously evaluated using:

- Full covariance matrices.
- Covariance regularization of 0.00001.
- Three initializations.
- Up to 300 EM iterations.
- Random state 42.

GMM component counts from two through six
were evaluated using BIC and AIC.

Six components achieved the lowest BIC and AIC
among those tested.

| GMM components | BIC | AIC |
|---|---:|---:|
| 2 | 25845.146566 | 25392.444151 |
| 3 | -22365.262517 | -23047.504184 |
| 4 | -36417.698388 | -37329.479308 |
| 5 | -44528.441763 | -45669.761936 |
| 6 | -51506.507895 | -52877.367320 |

All five GMM candidates converged.

Unlike silhouette, BIC and AIC evaluate
penalized probabilistic model fit.

These criteria are not directly interchangeable
with K-Means inertia or silhouette scores.

## 9. Adjusted Rand Index Comparison

The Adjusted Rand Index (ARI) was used to compare
customer assignments across clustering methods.

ARI measures assignment agreement while accounting
for agreement expected by chance.

It does not require matching numeric cluster labels.

### Results

| Comparison | Adjusted Rand Index |
|---|---:|
| K-Means 3 vs. GMM 3 | 0.786278 |
| K-Means 3 vs. GMM 6 | 0.546062 |

The three-cluster configurations demonstrated
substantial assignment agreement.

The six-component GMM produced a more detailed
partition, with lower agreement relative to
the three-cluster K-Means configuration.

These results describe agreement on one historical
training snapshot.

They do not establish stability across time.

## 10. Three-Cluster Cross-Tabulation

The following table compares the individual
customer assignments produced by K-Means
and three-component GMM.

| K-Means cluster | GMM component 0 | GMM component 1 | GMM component 2 |
|---|---:|---:|---:|
| 0 | 29 | 1913 | 30 |
| 1 | 9 | 223 | 1375 |
| 2 | 756 | 0 | 7 |

The corresponding broad groups were:

- K-Means cluster 0 and GMM component 1.
- K-Means cluster 1 and GMM component 2.
- K-Means cluster 2 and GMM component 0.

Under this correspondence, 4,044 of 4,342
customers received matching broad group
assignments.

Agreement percentage:

93.14%.

The correspondence was established from the
observed clustering assignments, not by assuming
that numeric component identifiers were equivalent.

This high agreement supports the finding that
both methods identify broadly similar purchasing
patterns.

However, it does not establish independent
cluster stability or business validity.

## 11. Matched-Sample Silhouette Comparison

A separate comparison evaluated all three
clustering solutions on the exact same
1,500 training customer profiles.

The sample was selected reproducibly
using NumPy's default random generator
with seed 42.

The transformed feature representation
was identical for each algorithm.

### Results

| Model | Matched-sample silhouette |
|---|---:|
| K-Means, 3 clusters | 0.335818 |
| GMM, 3 components | 0.316398 |
| GMM, 6 components | 0.158099 |

K-Means with three clusters achieved the
highest silhouette score of the three
solutions in this matched-sample comparison.

The earlier K-Means model-selection result
of 0.348898 used a different sampling procedure.

Therefore, 0.348898 should not be directly
compared against the matched-sample
GMM silhouette results.

The matched-sample results provide the
appropriate direct geometric comparison.

Silhouette evaluates geometric separation
and cohesion in the transformed feature space.

It does not assess probabilistic density fit
in the same way as GMM BIC and AIC.

## 12. Interpretation of the Comparison

K-Means and GMM optimize different objectives.

K-Means seeks compact groups based on
squared Euclidean distance.

GMM estimates a probabilistic mixture
distribution using Gaussian components.

The three-cluster solutions nevertheless
produced similar broad customer groups.

The six-component GMM captured additional
patterns, including divisions associated
with structural zeros and discrete
purchasing activity.

While the six-component GMM achieved a
better penalized training likelihood
than the smaller GMM configurations,
its geometric silhouette was lower.

Therefore, the evidence supports
different conclusions depending on
the evaluation objective.

For compact, interpretable segmentation,
three-cluster K-Means is a reasonable
exploratory choice among the tested settings.

For modeling the transformed feature
distribution, six-component GMM obtained
the lowest tested BIC and AIC.

Neither result establishes universal
superiority or externally validated
customer categories.

## 13. Automated Verification

Implementation:

- `src/kmeans_model.py`
- `tests/test_kmeans.py`

Verification results:

- 31 dedicated K-Means tests passed.
- 482 total BuyerPulse tests passed.
- Valid pipeline configuration verified.
- Invalid hyperparameters rejected.
- Latest training snapshot selection verified.
- One customer profile per customer verified.
- Training-only preprocessing verified.
- Validation, embargo, and test isolation verified.
- Target label exclusion verified.
- Invalid feature handling verified.
- Reproducibility verified.
- Input dataset immutability verified.

The existing 39 dedicated GMM tests
also remained passing.

No customer-level outputs were exported.

## 14. Scientific Limitations

1. The experiments used a single historical
   training snapshot.

2. Cluster stability across different dates
   was not assessed.

3. Both methods used the same seven
   historical purchasing features.

4. Correlated features may influence
   clustering distances and densities.

5. Discrete values and structural zeros
   strongly influence observed segments.

6. K-Means silhouette was estimated from
   reproducible subsamples rather than
   calculated across every customer.

7. GMM information criteria continued
   improving at the upper boundary
   of the tested component range.

8. Alternative feature sets, transformations,
   and covariance structures were not
   systematically evaluated.

9. No external labels exist to establish
   objectively correct customer segments.

10. Assignment agreement does not establish
    cluster stability or practical usefulness.

11. No downstream supervised predictive
    improvement was evaluated.

12. No held-out test evaluation was performed.

These limitations should be reported
when interpreting the segmentation.

## 15. Relationship to BuyerPulse's Main Objective

BuyerPulse remains a supervised binary
classification project.

Its target is:

`repeat_purchase_60d`

The primary question is whether a customer
will make another purchase within 60 days.

The supervised model comparison uses
Average Precision as its primary metric.

K-Means and GMM are additional unsupervised
experiments investigating customer behavior.

Their metrics must not be inserted into
the supervised Average Precision leaderboard.

No GMM-derived or K-Means-derived cluster
features were added to the supervised
predictive models in this phase.

## 16. Conclusion

K-Means and GMM were successfully evaluated
using the same 4,342 training customer profiles.

K-Means with three clusters achieved the
highest sampled silhouette score among
the tested K-Means configurations.

Three-cluster K-Means and three-component
GMM showed substantial agreement:

ARI = 0.786278.

The six-component GMM achieved the lowest
training BIC/AIC among the tested
GMM configurations.

The findings support a compact three-group
description of historical purchasing behavior,
while demonstrating that probabilistic density
modeling can produce finer divisions.

The analysis remains exploratory and does
not replace the main supervised classification task.

No validation, embargo, or held-out test
observations were used to fit or select clusters.

## 17. Next Steps

1. Commit the K-Means comparison report.
2. Re-run the full test suite.
3. Push the updated Phase 8B branch.
4. Create and review the pull request.
5. Continue to Phase 9 supervised model selection
   and controlled held-out evaluation.
