"""Phase 2 tests: dashboard data layer, navigation and Streamlit app startup.

The data-layer tests need only pandas. The app tests use Streamlit's official
``AppTest`` harness and are skipped automatically if Streamlit is not installed.
"""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bank_campaign import config
from bank_campaign import dashboard_data as dd
from dashboard import navigation


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(ROOT / "data" / "raw" / "bank.csv")


@pytest.fixture(scope="module")
def metadata():
    with open(ROOT / "models" / "model_metadata.json", encoding="utf-8") as fh:
        return json.load(fh)


# ------------------------------------------------------------ data layer
def test_dataset_summary_matches_original_csv(df):
    s = dd.dataset_summary(df)
    assert s["n_records"] == len(df)
    assert s["n_features"] == len(config.FEATURE_COLUMNS) == 15
    assert s["n_numeric"] == len(config.NUMERIC_FEATURES) == 6
    assert s["n_categorical"] == len(config.CATEGORICAL_FEATURES) == 9
    assert s["target_counts"]["yes"] == int((df["deposit"] == "yes").sum())
    assert s["target_counts"]["no"] == int((df["deposit"] == "no").sum())
    assert s["target_counts"]["yes"] + s["target_counts"]["no"] == len(df)


@pytest.mark.parametrize("column", ["deposit", "job", "education", "marital"])
def test_category_counts_match_value_counts(df, column):
    out = dd.category_counts(df, column)
    expected = df[column].value_counts().to_dict()
    assert dict(zip(out[column], out["count"])) == expected
    assert out["count"].sum() == len(df)
    assert abs(out["percent"].sum() - 100) < 0.5


def test_age_summary_matches_dataset(df):
    a = dd.age_summary(df)
    assert a["min"] == df["age"].min() and a["max"] == df["age"].max()


def test_category_counts_unknown_column_raises(df):
    with pytest.raises(KeyError):
        dd.category_counts(df, "not_a_column")


def test_model_overview_matches_saved_metadata(metadata):
    o = dd.model_overview(metadata)
    assert o["model_name"] == metadata["model_name"] == "Random Forest"
    for key in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        assert o[key] == metadata["test_metrics"][key]
    assert o["confusion_matrix"] == metadata["test_metrics"]["confusion_matrix"]["matrix"]
    assert o["test_rows"] == metadata["split"]["test_rows"]


def test_model_overview_missing_values_are_none_not_invented():
    o = dd.model_overview({})
    assert o["model_name"] is None and o["accuracy"] is None and o["f1"] is None


def test_loaders_read_real_files():
    assert dd.load_model_metadata()["model_name"]
    assert "input_feature_names" in dd.load_feature_schema()
    assert len(dd.load_dashboard_dataset()) > 0


def test_metadata_agrees_with_dataset_and_config(df, metadata):
    assert metadata["dataset"]["rows_raw"] == len(df)
    assert metadata["features"]["numeric"] == config.NUMERIC_FEATURES
    assert metadata["features"]["categorical"] == config.CATEGORICAL_FEATURES


# ------------------------------------------------------------ navigation
def test_navigation_items():
    assert navigation.PAGES == [
        "Home Dashboard", "Single Customer Prediction", "Bulk Customer Prediction",
        "Data Visualization", "Model Performance", "Feature Importance",
    ]
    assert navigation.IMPLEMENTED == set(navigation.PAGES)  # all six pages are built
    assert navigation.PLACEHOLDERS == {}


# ------------------------------------------------------------ Streamlit app
@pytest.fixture(scope="module")
def apptest():
    pytest.importorskip("streamlit")
    pytest.importorskip("plotly")
    from streamlit.testing.v1 import AppTest
    return AppTest


def _all_markdown(at):
    return " ".join(m.value for m in at.markdown)


def test_app_starts_and_home_shows_real_numbers(apptest, df, metadata):
    at = apptest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    assert not at.exception
    text = _all_markdown(at)
    assert f"{len(df):,}" in text
    assert "Total records" in text and "Input features" in text
    assert metadata["model_name"] in text
    assert f"{metadata['test_metrics']['accuracy']:.4f}" in text
    yes = int((df["deposit"] == "yes").sum())
    assert f"{yes:,}" in text


@pytest.mark.parametrize("page", navigation.PAGES)
def test_every_navigation_item_renders(apptest, page):
    at = apptest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    at.sidebar.radio(key="page").set_value(page).run()
    assert not at.exception
    assert page in _all_markdown(at)
    assert "not yet implemented" not in _all_markdown(at)
