"""Smoke-test prediction with the saved model. Usage: python scripts/predict_sample.py"""
import _bootstrap  # noqa: F401
import pandas as pd

from bank_campaign.predict import BankCampaignPredictor

# Illustrative input only - taken from the structure of the dataset's columns.
SAMPLE_CUSTOMERS = [
    {"age": 41, "job": "technician", "marital": "married", "education": "secondary", "default": "no",
     "balance": 1270, "housing": "yes", "loan": "no", "contact": "cellular", "day": 15, "month": "may",
     "campaign": 1, "pdays": -1, "previous": 0, "poutcome": "unknown"},
    {"age": 60, "job": "retired", "marital": "married", "education": "tertiary", "default": "no",
     "balance": 5200, "housing": "no", "loan": "no", "contact": "cellular", "day": 10, "month": "mar",
     "campaign": 1, "pdays": 90, "previous": 2, "poutcome": "success"},
]

if __name__ == "__main__":
    predictor = BankCampaignPredictor()
    print(f"Model: {predictor.metadata['model_name']}")
    result = predictor.predict(pd.DataFrame(SAMPLE_CUSTOMERS))
    print(pd.concat([pd.DataFrame(SAMPLE_CUSTOMERS)[["age", "job", "balance"]], result], axis=1).to_string())
