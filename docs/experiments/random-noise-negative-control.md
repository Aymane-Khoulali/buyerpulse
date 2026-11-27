# BuyerPulse — Random-Noise Negative-Control Experiment

## 1. Objective

Investigate whether adding an independently generated random feature
changes validation Average Precision and whether the resulting
classifier relies on that feature.

This is an exploratory **Random Forest diagnostic**, not a
modification or evaluation of the frozen Chronological Stacking
architecture.

## 2. Experimental Design

The original seven-feature Random Forest baseline is compared against
five independently generated eight-feature Random Forest models.

- Original model: seven engineered historical customer features.
- Experimental model: the same seven features plus `random_noise_control`.
- Noise distribution: independent standard normal draws.
- Noise seeds: 101, 202, 303, 404, 505.
- Random Forest hyperparameters: unchanged from the baseline.
- Training observations: 32,873 original training snapshots.
- Validation observations: 9,538 chronological validation snapshots.
- Evaluation metric: Average Precision.
- Noise importance: mean validation AP decrease after five independent
  permutations of the noise column per augmented model.

Noise is generated independently of target labels and separately for
training and validation observations.

No embargo or held-out test observations enter training or evaluation.

## 3. Reproducibility

Execute:

```bash
python -m scripts.analyze_random_noise_control
```

Machine-readable results are stored in:

`reports/tables/random_noise_control.csv`

The baseline Random Forest validation AP is reproduced before results
are written.

The original seven-feature dataset, frozen Stacking configuration,
and original final held-out evaluation remain unchanged.

## 4. Results

Original Random Forest validation AP: **0.6642219708**.

| Noise seed | Augmented validation AP | Change vs baseline | Noise permutation importance |
|---|---:|---:|---:|
| 101 | 0.664960 | +0.000738 | -0.000397 |
| 202 | 0.666191 | +0.001969 | +0.000030 |
| 303 | 0.665698 | +0.001476 | -0.000029 |
| 404 | 0.664586 | +0.000364 | -0.000209 |
| 505 | 0.665529 | +0.001307 | +0.000524 |

Summary:

- Mean augmented validation AP change: **+0.001171**.
- Standard deviation of AP changes across five noise seeds:
  **0.000630**.
- Mean noise permutation importance across five seeds:
  **-0.000016**.

Displayed values are rounded. The machine-readable CSV contains
the results at greater precision.

## 5. Interpretation

All five experimental Random Forest models showed slightly higher
validation AP than the original baseline.

However, these small increases **do not establish that random noise
contains useful predictive information**.

Adding an eighth feature changes the candidate-feature sampling
performed during Random Forest tree construction. Consequently,
different trees and splits can be learned even though the extra
feature is independently generated.

The mean importance of the random feature is approximately zero,
consistent with very limited reliance on the noise feature for
validation ranking.

Individual noise-importance values can be positive or negative due
to random variation.

## 6. Limitations

1. Only five noise seeds were evaluated. This is an exploratory
   diagnostic, not a statistically conclusive result.
2. The augmented classifiers share the same validation observations,
   so these runs are not independent validation datasets.
3. A near-zero noise permutation importance does not prove that a
   model is immune to overfitting.
4. Shuffling a feature measures model sensitivity on validation,
   not causal influence.
5. The findings concern Random Forest only. They must not be
   attributed to the frozen Chronological Stacking ensemble.
6. Validation AP changes must not be used to select or tune a new
   final model after the original held-out evaluation.

## 7. Conclusion

The random-noise negative control produced small validation AP
changes but near-zero mean permutation importance for the synthetic
feature.

This supports the use of random-noise controls as a useful
explainability diagnostic, while highlighting that small metric
changes should not automatically be interpreted as genuine
predictive improvements.

The previously selected Chronological Stacking model and its
reported final held-out results remain unchanged.
