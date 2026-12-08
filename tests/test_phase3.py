"""Phase 3 tests: Single Customer Prediction page."""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bank_campaign import config
from bank_campaign.predict import BankCampaignPredictor

SAMPLE = {"age": 40, "balance": 1000, "day": 15, "campaign": 1, "pdays": -1, "previous": 0,
          "job": "management", "marital": "married", "education": "tertiary", "default": "no",
          "housing": "yes", "loan": "no", "contact": "cellular", "month": "may", "poutcome": "unknown"}


def test_saved_model_predicts_yes_or_no():
    out = BankCampaignPredictor().predict(SAMPLE)
    assert out.loc[0, "prediction_label"] in ("yes", "no")
    assert 0 <= out.loc[0, "subscription_probability"] <= 1


def test_model_matches_real_rows():
    df = pd.read_csv(ROOT / "data" / "raw" / "bank.csv").head(20)
    out = BankCampaignPredictor().predict(df[config.FEATURE_COLUMNS])
    assert len(out) == 20 and set(out["prediction_label"]) <= {"yes", "no"}


def test_single_prediction_page_predict_button():
    pytest.importorskip("streamlit")
    pytest.importorskip("plotly")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    at.sidebar.radio(key="page").set_value("Single Customer Prediction").run()
    assert not at.exception
    assert len(at.number_input) == 6 and len(at.selectbox) == 9
    at.button[0].click().run()
    assert not at.exception
    shown = " ".join(m.value for m in at.success) + " ".join(m.value for m in at.warning)
    assert "Prediction:" in shown and ("Yes" in shown or "No" in shown)
