# BuyerPulse

![BuyerPulse, predicting repeat purchases within 60 days. UIR Engineering, ESIN, and TICLab logos.](docs/assets/buyerpulse-hero.png)

**Machine Learning Project · Université Internationale de Rabat · 2026–2027**

**Aymane Khoulali & Ghizlane Chahid** · Supervised by **Dr. Youness Moukafih**

BuyerPulse ranks existing retail customers by how likely they are to make another qualifying purchase in the next 60 days. It turns invoice lines into customer histories, compares ten model families, and explains both the stability of the ranking and the buyers the final model misses.

[Results](#held-out-results) · [Research pipeline](#research-pipeline) · [Dashboard](#research-dashboard) · [Quick start](#quick-start) · [Reproduce training](#reproduce-training) · [Reports](#reports-and-repository-map)

## Held-out results

| **0.6893** | **0.8004** | **77.90%** | **36.46%** |
| :---: | :---: | :---: | :---: |
| Average Precision | ROC-AUC | Precision at 0.50 | Recall at 0.50 |

Chronological Stacking achieved **0.6893 AP** on **15,830 snapshots from 5,438 customers** in August–October 2011. Positive prevalence, the random-ranking AP reference, was **0.3249**. At the frozen threshold of 0.50, the model identified **1,875 of 5,143** actual positive snapshots and missed **3,268**. The ranking can support a shortlist. A campaign that needs higher coverage would need to evaluate a different threshold on fresh data.

<details>
<summary><strong>Validation comparison and test confusion matrix</strong></summary>

| Metric | Validation | Held-out test |
| --- | ---: | ---: |
| Average Precision | 0.6671 | 0.6893 |
| Positive prevalence | 28.47% | 32.49% |
| ROC-AUC | 0.7991 | 0.8004 |
| Precision at 0.50 | 74.24% | 77.90% |
| Recall at 0.50 | 37.90% | 36.46% |
| F1 at 0.50 | 0.5018 | 0.4967 |

| Actual ↓ / Predicted → | No repeat purchase | Repeat purchase |
| --- | ---: | ---: |
| No repeat purchase | 10,155 | 532 |
| Repeat purchase | 3,268 | 1,875 |

AP depends on prevalence, so interpret the difference between periods with that change in mind. [Frozen held-out evaluation](docs/experiments/phase9-final-heldout-evaluation.md)

</details>

## Research pipeline

| Stage | What BuyerPulse does |
| --- | --- |
| **Clean** | Starts from **1,067,371** [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) invoice lines. Removes **22,523** verified overlap lines across worksheets and applies paid-purchase rules, leaving **791,014** qualifying lines. |
| **Build customer snapshots** | Groups paid lines into **36,939** purchase events and builds **77,165** customer-date snapshots across 19 monthly cutoffs. Seven features describe recency, frequency, gross spend, average order value, average purchase interval, activity in the past 30 days, and product diversity. |
| **Label in time** | Uses purchases strictly before the cutoff for features. The positive label requires a qualifying purchase from the cutoff to just before 60 days later. Every included label receives a complete observation window. |
| **Compare and freeze** | Fits models on April 2010–January 2011, selects by AP on April–May 2011, and holds out August–October 2011. Two embargo periods allow earlier outcomes to mature before the next partition. |

[Cleaning policy](docs/cleaning-policy.md) · [Cleaning audit](docs/evidence/cleaning-audit-results.md) · [Model freeze](docs/experiments/phase9-final-model-freeze.md)


### Dataset attribution

Chen, D. (2012). [Online Retail II](https://doi.org/10.24432/C5CG6D) [Dataset]. UCI Machine Learning Repository. The dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

BuyerPulse derives customer snapshots and aggregate results from the source workbook. Download the workbook separately from [UCI](https://archive.ics.uci.edu/dataset/502/online+retail+ii). The repository’s [MIT license](LICENSE) covers project code. The dataset and institutional logos have their own terms.

### What the experiments showed

- **Supervised comparison.** Ten families covered distance-based models, linear and quadratic discriminant models, trees, bagging, boosting, and stacking. Stacking led validation AP at **0.6671** using logistic regression, Random Forest, and XGBoost as base learners. A logistic meta-model combined scores from seven chronological out-of-fold splits. Random Forest and XGBoost were close, and AdaBoost led F1 at 0.50. [Leaderboard](report_final/tables/unified_model_leaderboard.csv) · [Tuning search](docs/experiments/model-tuning.md)
- **Customer segmentation.** K-Means and Gaussian Mixture Models found three broadly similar behavioral segments. Six Gaussian components scored best on AIC and BIC within the tested range, with one small group of 67 customers. [Segmentation comparison](docs/experiments/kmeans-gmm-comparison.md)
- **Explainability and errors.** Permuting purchase frequency and recency caused the largest validation AP drops. A five-seed noise control showed that small apparent AP gains can arise without meaningful new signal. Interval variability improved matched Random Forest validation AP, making it a candidate for follow-up on fresh data. [Permutation importance](report_final/figures/eda/stacking_permutation_importance.png) · [Noise control](docs/experiments/random-noise-negative-control.md) · [Feature ablation](docs/experiments/experimental-feature-engineering.md)
- **Threshold tradeoff.** On validation, moving from 0.50 to 0.30 found 738 additional positive snapshots and produced 977 additional false positives. The held-out evaluation used the frozen 0.50 threshold. [Validation thresholds](report_final/tables/stacking_validation_threshold_scenarios.csv)

The data come from one historical retailer. Performance on current customers, probability calibration, and the cost of false positives and false negatives would need to be measured before deployment.

## Research dashboard

![BuyerPulse dashboard showing aggregate model performance and classification metrics](report_final/figures/dashboard/overview_final.png)

The eight-page Streamlit dashboard lets you inspect the data, compare models by AP, ROC-AUC, or F1, and explore validation threshold scenarios. The dashboard displays aggregate evidence. For scoring new feature rows, use standalone inference below.

## Quick start

Use Python 3.12. From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Open the dashboard** using the committed aggregate results:

```bash
python -m streamlit run app/dashboard.py
```

**Score three synthetic profiles** using the committed model. This command works without the workbook or a training run:

```bash
python test.py --input artifacts/demo/sample_input.csv \
  --output models/buyerpulse_demo_predictions.csv
```

| Synthetic profile | Score (approx.) | Decision at 0.50 |
| --- | ---: | --- |
| Recent and frequent | 0.760 | Repeat purchase |
| Occasional | 0.325 | No repeat purchase |
| Inactive | 0.142 | No repeat purchase |

The input CSV supplies the seven numeric features. The output adds the positive-class score and binary decision. These synthetic profiles demonstrate inference. Load only trusted Joblib artifacts. [Input schema and model provenance](docs/final-model-deployment.md)

## Reproduce training

1. Download the [UCI Online Retail II workbook](https://archive.ics.uci.edu/dataset/502/online+retail+ii) to `data/raw/online_retail_II.xlsx`.
2. For strict reconstruction, use Python 3.12 and install the versions in `requirements-lock.txt`.
3. From the repository root, build the dataset, fit the frozen configuration, and score the synthetic examples with the rebuilt model:

```bash
python main.py
python test.py --model-dir models --input artifacts/demo/sample_input.csv \
  --output models/buyerpulse_rebuilt_predictions.csv
```

Training verifies the processed dataset checksum, fits on the **32,873 original training snapshots**, and saves the model and metadata under the Git-ignored `models/` directory. It checks that scores survive a save and reload. The saved model reconstructs the frozen configuration. The held-out metrics above come from the original recorded evaluation.

<details>
<summary><strong>Run all tests from a fresh checkout</strong></summary>

Three data integrity tests need the generated experimental dataset. With the original workbook in place and the Python environment activated:

```bash
python -m scripts.build_training_dataset
python -m scripts.build_experimental_dataset
python -m pytest -q
```

If both processed datasets already exist, run pytest directly. The builders protect existing files. Customer-level data and the workbook stay local.

</details>

## Reports and repository map

**[Six-page submission](reports/PDFs/Submission%20Report%20BP.pdf)** · **[Comprehensive report](reports/PDFs/Full%20Report%20BP.pdf)** · **[LaTeX source](report_final/)**

| Path | What’s there |
| --- | --- |
| [`src/`](src/) and [`scripts/`](scripts/) | Data preparation, learning, evaluation, diagnostics, export, and inference |
| [`app/`](app/) | Streamlit research dashboard |
| [`docs/`](docs/) | Methodology, experiment records, and deployment documentation |
| [`artifacts/`](artifacts/) | Reconstructed model, provenance metadata, and synthetic sample files |
| [`notebooks/`](notebooks/) and [`tests/`](tests/) | Research notebooks and automated checks |
| [`report_final/`](report_final/) | Report source, figures, and research tables |
