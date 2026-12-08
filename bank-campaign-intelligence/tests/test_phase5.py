"""Phase 5 tests: Model Performance + Feature Importance (real saved reports and model)."""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bank_campaign import config
from bank_campaign import dashboard_data as dd


@pytest.fixture(scope="module")
def comparison():
    return dd.load_model_comparison()


@pytest.fixture(scope="module")
def pipeline():
    return joblib.load(ROOT / "models" / "best_model.joblib")


def test_performance_table_matches_saved_reports(comparison):
    table = dd.performance_table(comparison)
    assert list(table["Model"]) == ["Logistic Regression", "Decision Tree", "Random Forest"]
    assert list(table.columns) == ["Model", "Accuracy", "Precision", "Recall", "F1-score"]
    with open(ROOT / "reports" / "evaluation_metrics.json", encoding="utf-8") as fh:
        report = json.load(fh)
    for _, row in table.iterrows():
        saved = report[row["Model"]]
        assert row["Accuracy"] == pytest.approx(saved["accuracy"], abs=1e-4)
        assert row["Precision"] == pytest.approx(saved["precision"], abs=1e-4)
        assert row["Recall"] == pytest.approx(saved["recall"], abs=1e-4)
        assert row["F1-score"] == pytest.approx(saved["f1"], abs=1e-4)


def test_selected_model_row_matches_metadata(comparison):
    meta = dd.load_model_metadata()
    selected = comparison[comparison["selected"]]["model"].tolist()
    assert selected == [meta["model_name"]] == ["Random Forest"]


def test_feature_importance_from_saved_model(pipeline):
    imp = dd.feature_importance(pipeline)
    assert imp["importance"].sum() == pytest.approx(1.0, abs=1e-6)
    assert (imp["importance"] >= 0).all()
    assert imp["importance"].is_monotonic_decreasing
    assert set(imp["original"]) == set(config.FEATURE_COLUMNS)
    assert "duration" not in set(imp["original"])
    assert len(imp) == len(pipeline.named_steps["classifier"].feature_importances_)


def test_importance_by_original_feature(pipeline):
    by = dd.importance_by_original_feature(dd.feature_importance(pipeline))
    assert len(by) == len(config.FEATURE_COLUMNS) == 15
    assert by["importance"].sum() == pytest.approx(1.0, abs=1e-6)


# ---------------------------------------------------------------- app pages
def _app(page):
    pytest.importorskip("streamlit")
    pytest.importorskip("plotly")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    at.sidebar.radio(key="page").set_value(page).run()
    return at


def test_model_performance_page_shows_real_numbers(comparison):
    at = _app("Model Performance")
    assert not at.exception and not at.error
    text = " ".join(m.value for m in at.markdown)
    assert "feature importance" in text.lower() and "What is feature importance?" in text
    tables = [d.value for d in at.dataframe]
    perf = next(t for t in tables if "Accuracy" in t.columns)
    rf = perf[perf["Model"] == "Random Forest"].iloc[0]
    assert rf["F1-score"] == pytest.approx(round(comparison.loc[2, "test_f1"], 4))
    assert len(perf) == 3
    assert len(at.get("plotly_chart")) == 2  # comparison chart + importance chart


def test_feature_importance_page_renders():
    at = _app("Feature Importance")
    assert not at.exception and not at.error
    assert len(at.get("plotly_chart")) == 1
