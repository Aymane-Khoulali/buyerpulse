# BuyerPulse

[![BuyerPulse — Predicting repeat purchases within 60 days. UIR Engineering, ESIN and TICLab.](docs/assets/buyerpulse-thumbnail.png)](reports/BuyerPulse.pdf)

**Which existing customers will buy again in the next 60 days?** BuyerPulse uses purchase history to rank likely repeat buyers. We turned over a million invoice lines into monthly customer snapshots and compared ten models. The Streamlit dashboard shows which buyers the model missed and how many false alarms it would take to reach more of them.

[View the 12 slides](reports/BuyerPulse.pdf) · [Read the six-page report](reports/PDFs/Submission%20Report%20BP.pdf) · [Try the demo](#quick-start) · [Explore the dashboard](#research-dashboard) · [Reproduce training](#reproduce-training)

**Aymane Khoulali & Ghizlane Chahid** · Supervised by **Dr. Youness Moukafih**<br>
Université Internationale de Rabat · Machine Learning Project · 2026–2027

## Held-out results

At a score threshold of **0.50**, about **78 of every 100 flagged cases** led to a repeat purchase. But the model caught only **36 of every 100 actual repeat cases**. A retailer with a small contact budget might value that shortlist. A team trying to reach most returning buyers would miss too many.

| Average precision | ROC-AUC | Precision at 0.50 | Recall at 0.50 |
| :---: | :---: | :---: | :---: |
| **0.6893** | **0.8004** | **77.90%** | **36.46%** |

The test covers **15,830 monthly snapshots from 5,438 customers** in August–October 2011. A customer can appear in multiple months. The positive share was 32.49%, the reference for a random ranking. Of 2,407 flags, 1,875 were correct. Another 3,268 positive cases went unflagged.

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

## Research dashboard

[![BuyerPulse Overview showing validation AP, precision, recall and classification outcomes](report_final/figures/dashboard/overview_final.png)](app/dashboard.py)

The eight-page Streamlit app reads saved aggregate results. **Overview shows validation AP of 0.6671.** The later held-out test produced the 0.6893 above.

| Open this page | Try this |
| --- | --- |
| **Model Leaderboard** | Switch from Average Precision to F1. Stacking leads the ranking metric, while AdaBoost leads F1 at 0.50. |
| **Error Investigation** | Select **Threshold sensitivity**. Move from 0.50 to 0.30 and compare the four figures below the slider. The upper summary stays at 0.50. |
| **Explainability** | Compare the effect of shuffling purchase frequency with the effect of shuffling average order value. |

On validation, lowering the threshold recovered **738** positive cases and added **977** false alarms. The slider changes the displayed scenario. The saved model still uses 0.50. [See all 11 scenarios](reports/tables/stacking_validation_threshold_scenarios.csv)

## Quick start

The dashboard and scoring demo both run locally with the files in this repository. You can skip the original workbook and model training for both.

Use Python 3.12. On macOS or Linux, run these commands in a terminal.

```bash
git clone https://github.com/Aymane-Khoulali/buyerpulse.git
cd buyerpulse
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Score three synthetic profiles** with the saved model.

```bash
python test.py --input artifacts/demo/sample_input.csv \
  --output models/buyerpulse_demo_predictions.csv
```

| Profile | Score | Decision at 0.50 |
| --- | ---: | --- |
| Recent and frequent | 0.760 | Repeat purchase |
| Occasional | 0.325 | No repeat purchase |
| Inactive | 0.142 | No repeat purchase |

Compare the [seven input features](artifacts/demo/sample_input.csv) with the [expected output](artifacts/demo/sample_predictions.csv). The command adds a score and a binary decision. These example scores illustrate model behavior. Their calibration on a new population remains untested. Load only trusted Joblib files. [Model provenance](docs/final-model-deployment.md)

**Launch the dashboard** and open the local URL printed in the terminal.

```bash
python -m streamlit run app/dashboard.py
```

## Research pipeline

| Stage | Method |
| --- | --- |
| [Clean invoice lines](src/cleaning.py) | From 1,067,371 lines in UCI Online Retail II, remove 22,523 overlapping worksheet rows and apply the [paid-purchase rules](docs/cleaning-policy.md). This leaves 791,014 qualifying lines and 36,939 customer–invoice events. |
| [Build snapshots](src/features.py) | At 19 monthly cutoffs, compute seven features from earlier purchases only. They cover recency, order count, gross spending, average order value, average order interval, orders in the last 30 days and product variety. |
| [Define the outcome](src/target_labeling.py) | A positive snapshot has a purchase from the cutoff up to, but excluding, day 60. Require a complete outcome window. Across 77,165 snapshots, 18,924 fall in gaps between partitions so earlier labels have time to mature. |
| [Train the stack](src/stacking.py) | Seven forward folds generate 25,566 out-of-fold rows. A logistic regression combines scores from logistic regression, Random Forest and XGBoost. Each fold trains only on earlier rows with known outcomes. |
| [Evaluate once](docs/experiments/phase9-final-model-freeze.md) | Train on April 2010–January 2011, select by validation AP in April–May 2011, then freeze the seven features, model and threshold before testing on August–October 2011. |

### What the experiments showed

- **The lead was small.** Stacking beat Random Forest by 0.0029 validation AP. The 95% bootstrap interval for the AP difference with XGBoost included zero. A simpler model remains a reasonable alternative. [Model comparison](reports/tables/unified_model_leaderboard.csv) · [Uncertainty analysis](docs/experiments/phase9-finalist-selection-evidence.md)
- **The model missed less frequent buyers.** Missed positives had a median of three earlier orders versus thirteen for positives the model caught. Shuffling order count or recency caused the largest AP losses. [Error profiles](reports/tables/stacking_false_negative_profiles.csv) · [Feature importance](reports/figures/eda/stacking_permutation_importance.png)
- **New features need fresh evidence.** Order interval variability improved a separate Random Forest experiment. A five-seed noise control also produced small gains. We kept the original seven features. [Noise control](docs/experiments/random-noise-negative-control.md) · [Feature comparison](docs/experiments/experimental-feature-engineering.md)
- **Customer segments were exploratory.** K-Means favored three groups by sampled silhouette. A Gaussian mixture favored six components by AIC and BIC. Neither supplied inputs to the classifier. [Clustering study](docs/experiments/kmeans-gmm-comparison.md)

The study covers one historical retailer. A new rollout would need recent data and a contact budget. Measuring whether outreach causes additional purchases would require a controlled campaign.

**Run the dashboard and inference tests** without downloading customer data. Use a second terminal with the same virtual environment active, or stop Streamlit first.

```bash
python -m pytest -q tests/test_dashboard.py tests/test_inference.py tests/test_demo_predictions.py
```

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

Four tests require local data files. Three use the experimental dataset and one checks the original training dataset. With the original workbook in place and the Python environment activated:

```bash
python -m scripts.build_training_dataset
python -m scripts.build_experimental_dataset
python -m pytest -q
```

If both processed datasets already exist, run pytest directly. The builders protect existing files. Customer-level data and the workbook stay local.

</details>

## Reports and repository map

**[Presentation](reports/BuyerPulse.pdf)** · **[Six-page submission](reports/PDFs/Submission%20Report%20BP.pdf)** · **[Comprehensive report](reports/PDFs/Full%20Report%20BP.pdf)** · **[LaTeX source](report_final/)**

| Path | What’s there |
| --- | --- |
| [`src/`](src/) and [`scripts/`](scripts/) | Data preparation, learning, evaluation, diagnostics, export, and inference |
| [`app/`](app/) | Streamlit research dashboard |
| [`docs/`](docs/) | Methodology, experiment records, and deployment documentation |
| [`artifacts/`](artifacts/) | Reconstructed model, provenance metadata, and synthetic sample files |
| [`notebooks/`](notebooks/) and [`tests/`](tests/) | Research notebooks and automated checks |
| [`report_final/`](report_final/) | Report source, figures, and research tables |

## Dataset and license

Chen, D. (2012). [Online Retail II](https://doi.org/10.24432/C5CG6D) [Dataset]. UCI Machine Learning Repository. The dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

BuyerPulse derives customer snapshots and aggregate results from the source workbook. Download the workbook separately from [UCI](https://archive.ics.uci.edu/dataset/502/online+retail+ii). The repository’s [MIT license](LICENSE) covers project code. The dataset and institutional logos have their own terms.
