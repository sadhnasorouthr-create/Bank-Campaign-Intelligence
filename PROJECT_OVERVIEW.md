# Project Overview - Bank Campaign Intelligence System

*Educational prototype. See `README.md` for setup and results.*

## The idea in one line
Use a customer's profile and campaign history to predict whether they will subscribe to a bank term deposit, and present that through a small Streamlit dashboard.

## Complete flow
```
data/raw/bank.csv
      |  scripts/inspect_data.py     -> reports/data_quality_report.json
      v
src/bank_campaign/train.py           (run with scripts/train_model.py)
  1. load + validate data
  2. drop `duration` (leakage), map deposit no/yes -> 0/1
  3. one stratified 80/20 split (random_state=42)
  4. Pipeline = preprocessing + classifier, for 3 models
  5. 5-fold CV F1 on the training split -> pick the best model
  6. evaluate on the test split
      v
models/best_model.joblib  + model_metadata.json + feature_names.json
reports/model_comparison.csv + evaluation_metrics.json + confusion_matrices.json
      v
src/bank_campaign/predict.py  (BankCampaignPredictor: load once, predict)
      v
app.py  ->  dashboard/views/*   (Streamlit, six pages)
```
Training is a one-off step; the trained model and reports are already included, so the app only **reads** them.

## The six pages
| Page | What a user does | Data source |
|---|---|---|
| Home Dashboard | See dataset size, feature counts, class balance, selected model and its test metrics, distribution charts | `bank.csv`, `model_metadata.json` |
| Single Customer Prediction | Fill a 15-field form, press **Predict**, get Yes/No and probability | saved model |
| Bulk Customer Prediction | Upload a CSV, get Yes/No for every row, see a summary, download the result | saved model |
| Data Visualization | Pick a feature, see the subscription rate per category or range | `bank.csv` |
| Model Performance | Compare the three models (table + chart), see Random Forest feature importance | `model_comparison.csv`, saved model |
| Feature Importance | Same importance view on its own page | saved model |

## Key design decisions
- **One pipeline, saved whole:** preprocessing is stored inside the model file, so prediction applies exactly the same steps as training.
- **No leakage:** `duration` is excluded; the test set is never used to choose the model.
- **No invented numbers:** every figure in the app is computed from `bank.csv` or read from `models/` and `reports/`.
- **UI-free logic:** calculations live in `src/bank_campaign/`, so they can be tested without Streamlit.

## Typical demonstration order
1. Home Dashboard - dataset and selected model.
2. Data Visualization - pick `month` or `job` to see how subscription rate varies.
3. Single Customer Prediction - predict one customer.
4. Bulk Customer Prediction - upload a slice of `bank.csv` and download results.
5. Model Performance - compare models, then the feature-importance chart.

## What is from the internship and what is not
The internship work is the notebook `notebooks/sadhna_bank.ipynb` (unchanged). The pipeline, saved model, reports, dashboard, prediction pages, tests and documentation are an **independent extension** added afterwards. `docs/ORIGINAL_NOTEBOOK_REVIEW.md` lists what was reused and what changed.
