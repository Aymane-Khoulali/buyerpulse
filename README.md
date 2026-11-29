# BuyerPulse

![BuyerPulse: 60-day repeat-purchase prediction. Institutional logos for UIR Engineering, ESIN, and TICLab.](docs/assets/buyerpulse-hero.png)

**Aymane Khoulali and Ghizlane Chahid**<br>
**Supervised by Dr. Youness Moukafih** · Université Internationale de Rabat · 2026–2027

BuyerPulse ranks existing retail customers by their likelihood of making a qualifying repeat purchase within 60 days. It uses only features available at each scoring date and evaluates the model on a later, held-out period.

[Six-page submission](reports/PDFs/Submission%20Report%20BP.pdf) · [Full report](reports/PDFs/Full%20Report%20BP.pdf) · [Quick start](#quick-start) · [Training](#reproduce-training-from-the-workbook) · [Model documentation](docs/final-model-deployment.md)

## Results

Chronological Stacking led Average Precision (AP) among ten supervised model families on validation. The ensemble combines logistic regression, random forest, and XGBoost with a logistic regression meta-classifier.

| Metric | Validation | Held-out test |
| --- | ---: | ---: |
| Average Precision | 0.6671 | 0.6893 |
| Positive prevalence (random ranking AP reference) | 28.47% | 32.49% |
| ROC-AUC | 0.7991 | 0.8004 |
| Precision at 0.50 | 74.24% | 77.90% |
| Recall at 0.50 | 37.90% | 36.46% |
| F1 at 0.50 | 0.5018 | 0.4967 |

The held-out test used 15,830 customer snapshots from August to October 2011. At the frozen threshold, the model found 1,875 of 5,143 actual positive snapshots. Its ranking can support prioritization, while the recall and age of the single-retailer data limit operational use. The [frozen evaluation record](docs/experiments/phase9-final-heldout-evaluation.md) documents the final protocol. The saved artifact reconstructs the frozen configuration using the original training partition.

## Quick start

Use Python 3.12. From a terminal:

```bash
git clone https://github.com/Aymane-Khoulali/buyerpulse.git
cd buyerpulse
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run standalone inference with the committed model and three synthetic profiles. No workbook or training run is needed.

```bash
python test.py --input artifacts/demo/sample_input.csv --output models/buyerpulse_demo_predictions.csv
```

The output adds a positive-class score and the prediction at threshold 0.50. The input columns are `recency_days`, `frequency`, `monetary`, `average_order_value`, `avg_days_between_orders`, `purchase_frequency_30d`, and `unique_products`. The sample rows are synthetic and demonstrate the software. Load only trusted Joblib artifacts. [Model provenance and expected sample results](docs/final-model-deployment.md)

Run the dashboard on aggregate project evidence:

```bash
python -m streamlit run app/dashboard.py
```

## Reproduce training from the workbook

1. Download [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) and save it as `data/raw/online_retail_II.xlsx`. The raw workbook and customer-level data stay local.
2. For strict reconstruction, install the versions in `requirements-lock.txt` and use Python 3.12. The exporter checks the processed CSV against the frozen SHA-256 before fitting and stops if it differs.
3. Run the training entry point from the repository root:

```bash
python main.py
python test.py --model-dir models --input artifacts/demo/sample_input.csv --output models/buyerpulse_rebuilt_predictions.csv
```

The training command loads and cleans the workbook, builds the historical features and future labels, then fits the frozen configuration on the 32,873 training snapshots and saves the model and metadata under `models/`. It verifies that the saved model returns the same scores after reloading. Use `python main.py --help` for input and output options. Reconstruction does not rerun held-out scoring.

## Run the full test suite

Three data integrity tests require the generated experimental dataset. With the UCI workbook in place, run these commands on a fresh clone:

```bash
python -m scripts.build_training_dataset
python -m scripts.build_experimental_dataset
python -m pytest -q
```

If both processed datasets already exist, run pytest directly. The builders protect existing outputs. Dashboard and inference use the committed aggregates and model artifact, so they can run before these dataset builds.

## Research and repository map

| Path | Contents |
| --- | --- |
| [`src/`](src/) and [`scripts/`](scripts/) | Data preparation, learning, evaluation, diagnostics, export, and inference |
| [`app/`](app/) | Eight-page Streamlit dashboard for aggregate results and exploratory validation scenarios |
| [`docs/`](docs/) | Cleaning rules, cutoff conventions, model freeze, experiments, and reproducibility |
| [`tests/`](tests/) and [`notebooks/`](notebooks/) | Automated checks and research notebooks |
| [`artifacts/`](artifacts/) | Reconstructed model, provenance metadata, and synthetic examples |
| [`report_final/`](report_final/) | LaTeX sources, research figures, and report build instructions |

The research also covers K-Means and Gaussian Mixture Models, permutation importance, a random-noise negative control, false negatives, threshold sensitivity, and exploratory feature ablation. The final test configuration uses the original seven features and the frozen 0.50 threshold.
