"""Phase 4 tests: Bulk Customer Prediction (CSV upload, validation, predictions)."""
import io
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bank_campaign import bulk_predict, config
from bank_campaign.predict import BankCampaignPredictor


@pytest.fixture(scope="module")
def predictor():
    return BankCampaignPredictor()


@pytest.fixture(scope="module")
def raw():
    return pd.read_csv(ROOT / "data" / "raw" / "bank.csv")


def _csv(df):
    return io.BytesIO(df.to_csv(index=False).encode("utf-8"))


def test_upload_and_predict_all_rows(predictor, raw):
    sample = raw.head(50)  # includes 'duration' and 'deposit' columns: extras must be ignored
    result = bulk_predict.predict_bulk(bulk_predict.read_csv(_csv(sample)), predictor)
    assert len(result) == 50
    assert set(result["prediction"]) <= {"Yes", "No"}
    assert result["subscription_probability"].between(0, 1).all()
    assert list(result.columns[:len(sample.columns)]) == list(sample.columns)  # original data kept


def test_bulk_matches_model_directly(predictor, raw):
    sample = raw.head(100)[config.FEATURE_COLUMNS]
    result = bulk_predict.predict_bulk(sample, predictor)
    expected = predictor.pipeline.predict(sample)
    assert (result["prediction"] == ["Yes" if p == 1 else "No" for p in expected]).all()


def test_duration_not_required(predictor, raw):
    sample = raw.head(5)[config.FEATURE_COLUMNS]
    assert "duration" not in sample.columns
    assert len(bulk_predict.predict_bulk(sample, predictor)) == 5


def test_summary_counts(predictor, raw):
    result = bulk_predict.predict_bulk(raw.head(200), predictor)
    s = bulk_predict.summarize(result)
    assert s["total"] == 200 and s["yes"] + s["no"] == 200
    assert s["yes"] == int((result["prediction"] == "Yes").sum())


def test_missing_columns_error(predictor, raw):
    sample = raw.head(5).drop(columns=["age", "job"])
    with pytest.raises(bulk_predict.BulkInputError) as exc:
        bulk_predict.predict_bulk(sample, predictor)
    assert "age" in str(exc.value) and "job" in str(exc.value)


def test_non_numeric_value_error(predictor, raw):
    sample = raw.head(5)[config.FEATURE_COLUMNS].copy()
    sample["age"] = ["abc"] * 5
    with pytest.raises(bulk_predict.BulkInputError):
        bulk_predict.predict_bulk(sample, predictor)


def test_empty_and_invalid_files():
    with pytest.raises(bulk_predict.BulkInputError):
        bulk_predict.read_csv(io.BytesIO(b""))
    with pytest.raises(bulk_predict.BulkInputError):
        bulk_predict.read_csv(io.BytesIO(",".join(config.FEATURE_COLUMNS).encode()))  # header only
    with pytest.raises(bulk_predict.BulkInputError):
        bulk_predict.read_csv(io.BytesIO(b"\xff\xfe\x00\x81\x82\x83"))  # binary garbage


def test_bulk_page_renders():
    pytest.importorskip("streamlit")
    pytest.importorskip("plotly")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    at.sidebar.radio(key="page").set_value("Bulk Customer Prediction").run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown) + " ".join(m.value for m in at.info)
    assert "Bulk Customer Prediction" in text and "Upload a CSV file" in text


# ---------------------------------------------------- end-to-end through the app
def _bulk_app():
    pytest.importorskip("streamlit")
    pytest.importorskip("plotly")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    at.sidebar.radio(key="page").set_value("Bulk Customer Prediction").run()
    return at


def test_app_upload_shows_results_and_download(raw):
    at = _bulk_app()
    data = raw.head(40).to_csv(index=False).encode("utf-8")
    at.get("file_uploader")[0].upload("customers.csv", data, "text/csv").run()
    assert not at.exception and not at.error
    assert any("40" in s.value for s in at.success)
    assert len(at.dataframe) == 1
    shown = at.dataframe[0].value
    assert "prediction" in shown.columns and len(shown) == 40
    assert len(at.metric) == 3


def test_app_missing_columns_shows_error(raw):
    at = _bulk_app()
    data = raw.head(10).drop(columns=["balance", "month"]).to_csv(index=False).encode("utf-8")
    at.get("file_uploader")[0].upload("bad.csv", data, "text/csv").run()
    assert not at.exception
    assert len(at.error) == 1
    assert "balance" in at.error[0].value and "month" in at.error[0].value
    assert len(at.dataframe) == 0


def test_app_empty_file_shows_error():
    at = _bulk_app()
    at.get("file_uploader")[0].upload("empty.csv", b"", "text/csv").run()
    assert not at.exception
    assert len(at.error) == 1 and "empty" in at.error[0].value.lower()
