# Bank Campaign Intelligence System

> **Educational prototype.** This project was built for learning and demonstration. It is not
> a production system and must not be used to make real lending, marketing or customer decisions.

## Introduction
The Bank Campaign Intelligence System is a Streamlit application that predicts whether a bank
customer will subscribe to a term deposit after a marketing campaign. It combines a saved
Random Forest model with a six-page dashboard for exploring the data, making single and bulk
predictions, and reviewing model performance.

### What came from the internship and what was added later
| | Work |
|---|---|
| **Original internship project** | The notebook `notebooks/sadhna_bank.ipynb` (kept unchanged): data checks, EDA charts, dropping `duration`, label encoding, and three models (Logistic Regression, Decision Tree, Random Forest) evaluated by accuracy. It reported Random Forest as best at 72.5% accuracy. |
| **Independent extension (not part of the internship)** | Everything else: the reusable training pipeline and saved model, the evaluation reports, the Streamlit dashboard, the prediction pages, the performance and feature-importance views, the tests and this documentation. See `docs/ORIGINAL_NOTEBOOK_REVIEW.md` for exactly what was reused and what changed. |

## Problem Statement
A bank runs telemarketing campaigns to sell term deposits, but contacting every customer is
costly and most contacts do not subscribe (in this dataset, 5,289 of 11,162 did). The problem is
to predict, from a customer's profile and campaign history, whether they will subscribe, so that
campaign effort can be better targeted.

## Objectives
- Build a clean, reproducible ML workflow (validation, preprocessing, training, evaluation, saved model).
- Compare three classification algorithms fairly on the same train/test split.
- Provide a dashboard to explore the data and the model.
- Predict for one customer (form) and for many customers (CSV upload) using the saved model.
- Show saved evaluation results and which features the model relies on.

## Technology Stack
| Purpose | Tool |
|---|---|
| Language | Python 3 (tested on 3.12.3) |
| Data handling | pandas, numpy |
| Machine learning | scikit-learn (Pipeline, ColumnTransformer, models, metrics) |
| Model saving | joblib |
| Dashboard | Streamlit |
| Charts | Plotly |
| Testing | pytest (and Streamlit's `AppTest`) |

## Dataset Description
`data/raw/bank.csv`: 11,162 rows, 17 columns, no missing values, no duplicate rows.
- **Target:** `deposit` (`no` 5,873 / `yes` 5,289), mapped to 0 / 1.
- **Numeric inputs (6):** `age, balance, day, campaign, pdays, previous`
- **Categorical inputs (9):** `job, marital, education, default, housing, loan, contact, month, poutcome`
- **Excluded:** `duration` (call length is only known after the call, so using it would leak the outcome; the original notebook also dropped it). It is **not** required for any prediction.
- `unknown` is a real category value, and `pdays = -1` means "not previously contacted".

## Machine Learning Algorithms
Three baseline models (default settings, no tuning), all trained on one stratified 80/20 split (`random_state=42`):
1. **Logistic Regression**
2. **Decision Tree**
3. **Random Forest** (300 trees) - selected, because it had the best 5-fold cross-validated F1 on the training split.

Preprocessing (median/most-frequent imputation, standard scaling of numbers, one-hot encoding of
categories) is part of the same scikit-learn `Pipeline` as the classifier and is fitted on training data only.
The test set is used only for the final report.

## Project Modules
| Module | Where | What it does |
|---|---|---|
| Training workflow | `src/bank_campaign/` (`data_loader`, `preprocessing`, `models`, `evaluate`, `train`) | Validate data, train and compare models, save the best one and the reports |
| Prediction | `src/bank_campaign/predict.py` | `BankCampaignPredictor` loads the saved pipeline and predicts |
| Bulk helpers | `src/bank_campaign/bulk_predict.py` | Read and validate an uploaded CSV, score it, summarise it |
| Dashboard data layer | `src/bank_campaign/dashboard_data.py` | UI-free calculations behind the dashboard |
| **Home Dashboard** | `dashboard/views/home.py` | Dataset KPIs, selected model metrics, distribution charts |
| **Single Customer Prediction** | `dashboard/views/single_prediction.py` | Form with the 15 input features, Yes/No result with probability |
| **Bulk Customer Prediction** | `dashboard/views/bulk_prediction.py` | Upload CSV, validate columns, predict all rows, summary, download |
| **Data Visualization** | `dashboard/views/data_visualization.py` | Subscription rate for any chosen input feature |
| **Model Performance** | `dashboard/views/model_performance.py` | Model comparison table and chart, Random Forest feature importance |
| **Feature Importance** | same file | The importance section on its own page |
| Scripts | `scripts/` | `inspect_data.py`, `train_model.py`, `predict_sample.py` |
| Tests | `tests/` | `test_phase1.py` ... `test_phase6.py` |

## Folder Structure
```
bank-campaign-intelligence/
├── app.py                        Streamlit entry point (sidebar + page routing)
├── README.md                     this file
├── PROJECT_OVERVIEW.md           how the whole project fits together
├── requirements.txt              app dependencies
├── requirements-dev.txt          app + pytest
├── .streamlit/config.toml        Streamlit theme/server settings
├── data/
│   ├── raw/bank.csv              original dataset
│   └── processed/                (empty, reserved)
├── notebooks/
│   └── sadhna_bank.ipynb         original internship notebook (unchanged)
├── src/bank_campaign/
│   ├── config.py                 paths, column lists, split/CV settings
│   ├── data_loader.py            load, validate, data-quality report
│   ├── preprocessing.py          ColumnTransformer + Pipeline
│   ├── models.py                 the three candidate models
│   ├── evaluate.py               metrics, confusion matrix
│   ├── train.py                  full training workflow
│   ├── predict.py                BankCampaignPredictor
│   ├── bulk_predict.py           CSV validation + bulk scoring
│   ├── dashboard_data.py         data layer for the dashboard
│   └── utils.py
├── dashboard/
│   ├── bootstrap.py              makes src/ importable
│   ├── navigation.py             the six page names
│   ├── theme.py  components.py  charts.py  data_access.py
│   └── views/
│       ├── home.py
│       ├── single_prediction.py
│       ├── bulk_prediction.py
│       ├── data_visualization.py
│       └── model_performance.py
├── models/
│   ├── best_model.joblib         saved Random Forest pipeline
│   ├── model_metadata.json       model info, versions, metrics
│   └── feature_names.json        input schema (columns, ranges, categories)
├── reports/
│   ├── model_comparison.csv  evaluation_metrics.json
│   └── confusion_matrices.json  data_quality_report.json
├── scripts/                      inspect_data.py, train_model.py, predict_sample.py
├── tests/                        test_phase1.py ... test_phase6.py, conftest.py
└── docs/ORIGINAL_NOTEBOOK_REVIEW.md
```

## Installation
Requires a recent Python 3 (tested on 3.12.3; recent scikit-learn releases need a recent Python). From the project root:
```bash
python -m venv .venv
# Windows (PowerShell):  .venv\Scripts\Activate.ps1
# Windows (cmd):         .venv\Scripts\activate.bat
# macOS / Linux:         source .venv/bin/activate
pip install -r requirements-dev.txt
```
`requirements.txt` is enough if you only want to run the app. (Use `python3` / `pip3` on macOS/Linux if needed.)
The original notebook additionally uses `matplotlib` and `seaborn`; install them (`pip install matplotlib seaborn jupyter`) only if you want to re-run it.

## How to Run
```bash
streamlit run app.py              # start the dashboard (opens in the browser)
python -m pytest -q               # run all tests
python scripts/inspect_data.py    # data-quality report
python scripts/predict_sample.py  # predict two sample customers with the saved model
python scripts/train_model.py     # OPTIONAL: retrain and overwrite models/ and reports/
```
The saved model and reports are already included, so training is **not** needed to use the app.

## Model Evaluation Results
Held-out test set (2,233 rows), produced by `scripts/train_model.py` and stored in `reports/`.
Precision, recall and F1 are for the positive class (`yes`).

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | CV F1 (train split) |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.6955 | 0.7328 | 0.5624 | 0.6364 | 0.7579 | 0.6501 |
| Decision Tree | 0.6364 | 0.6208 | 0.5974 | 0.6089 | 0.6344 | 0.6221 |
| **Random Forest (selected)** | **0.7241** | **0.7494** | **0.6276** | **0.6831** | **0.7795** | **0.6898** |

Confusion matrices (rows = actual no/yes, columns = predicted no/yes):
Logistic Regression `[[958, 217], [463, 595]]` · Decision Tree `[[789, 386], [426, 632]]` · Random Forest `[[953, 222], [394, 664]]`.

Feature importance (Random Forest, summed per input feature): the most important are `balance`, `age`,
`day`, `month` and `job`. The Model Performance page shows all 15. Importance describes what the model
uses, not what causes a customer to subscribe.

These numbers differ slightly from the notebook's (Random Forest 72.5% accuracy) because the extension
uses a different split and encoding; the conclusion that Random Forest is the best of the three is the same.

## Limitations
- **Educational prototype**, not validated for real-world use.
- **Moderate accuracy:** about 72% accuracy and 0.68 F1 for the best model; roughly 37% of actual subscribers are missed (recall 0.6276).
- **Baseline models:** default settings, no hyper-parameter tuning, no other algorithms tried.
- **Single dataset:** one historical campaign dataset; results may not carry over to other banks, periods or markets. Customers are not tracked over time, so no fairness or drift analysis was done.
- **No `duration`:** deliberately excluded to avoid leakage, which lowers accuracy compared with models that use it.
- **Model/library versions:** `best_model.joblib` was saved with scikit-learn 1.9.1. A different scikit-learn version may warn or fail to load it; if so, run `python scripts/train_model.py` to regenerate it (metrics may change slightly).
- **Bulk upload:** values outside the training ranges or unseen categories are accepted and scored, but predictions for them are less reliable. Rows with blank values are filled with the training median/most-frequent value.
- **Feature importance** from a Random Forest can favour numeric and high-cardinality features and shows association, not causation.
- The app has no login, database or deployment configuration.
