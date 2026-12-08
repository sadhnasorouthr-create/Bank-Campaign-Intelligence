"""Phase 6 tests: final review - all pages, imports, requirements, docs, scripts."""
import ast
import importlib
import subprocess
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

SOURCE_DIRS = ["src", "dashboard", "scripts", "tests"]


def _py_files():
    files = [ROOT / "app.py"]
    for d in SOURCE_DIRS:
        files += [p for p in (ROOT / d).rglob("*.py")]
    return files


# ------------------------------------------------------- Data Visualization data layer
@pytest.fixture(scope="module")
def df():
    return pd.read_csv(ROOT / "data" / "raw" / "bank.csv")


@pytest.mark.parametrize("feature", config.FEATURE_COLUMNS)
def test_subscription_rate_is_consistent_for_every_feature(df, feature):
    r = dd.subscription_rate_by_feature(df, feature)
    assert r["customers"].sum() == len(df)
    assert r["subscribed"].sum() == int((df["deposit"] == "yes").sum())
    assert ((r["subscribed"] / r["customers"] * 100).round(2) == r["rate_pct"]).all()


def test_subscription_rate_matches_manual_count(df):
    r = dd.subscription_rate_by_feature(df, "housing").set_index("group")
    for value in ("yes", "no"):
        sub = df[df["housing"] == value]
        assert r.loc[value, "customers"] == len(sub)
        assert r.loc[value, "subscribed"] == int((sub["deposit"] == "yes").sum())


def test_subscription_rate_rejects_duration_and_unknown_columns(df):
    for bad in ("duration", "deposit", "nope"):
        with pytest.raises(KeyError):
            dd.subscription_rate_by_feature(df, bad)


# ------------------------------------------------------------------ all six pages
def _app():
    pytest.importorskip("streamlit")
    pytest.importorskip("plotly")
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()


def test_sidebar_has_exactly_the_six_pages():
    at = _app()
    assert list(at.sidebar.radio(key="page").options) == [
        "Home Dashboard", "Single Customer Prediction", "Bulk Customer Prediction",
        "Data Visualization", "Model Performance", "Feature Importance"]


@pytest.mark.parametrize("page", navigation.PAGES)
def test_each_page_renders_without_errors_or_placeholders(page):
    at = _app()
    at.sidebar.radio(key="page").set_value(page).run()
    assert not at.exception and not at.error
    text = " ".join(m.value for m in at.markdown).lower()
    assert "not yet implemented" not in text and "coming soon" not in text


def test_data_visualization_works_for_every_feature():
    at = _app()
    at.sidebar.radio(key="page").set_value("Data Visualization").run()
    for feature in config.FEATURE_COLUMNS:
        at.selectbox(key="viz_feature").set_value(feature).run()
        assert not at.exception and not at.error
        assert len(at.get("plotly_chart")) == 1 and len(at.dataframe) == 1


def test_single_prediction_page_gives_yes_or_no():
    at = _app()
    at.sidebar.radio(key="page").set_value("Single Customer Prediction").run()
    at.button[0].click().run()
    assert not at.exception
    shown = " ".join(m.value for m in list(at.success) + list(at.warning))
    assert "Prediction:" in shown


# ------------------------------------------------------- imports and packaging
def test_every_module_imports():
    pytest.importorskip("streamlit")
    for name in ["bank_campaign.config", "bank_campaign.data_loader", "bank_campaign.preprocessing",
                 "bank_campaign.models", "bank_campaign.evaluate", "bank_campaign.train",
                 "bank_campaign.predict", "bank_campaign.bulk_predict", "bank_campaign.dashboard_data",
                 "bank_campaign.utils", "dashboard.theme", "dashboard.components", "dashboard.charts",
                 "dashboard.data_access", "dashboard.navigation", "dashboard.views.home",
                 "dashboard.views.single_prediction", "dashboard.views.bulk_prediction",
                 "dashboard.views.data_visualization", "dashboard.views.model_performance"]:
        importlib.import_module(name)


def test_requirements_cover_every_third_party_import():
    local = {"bank_campaign", "dashboard", "_bootstrap", "conftest"}
    aliases = {"sklearn": "scikit-learn"}
    found = set()
    for path in _py_files():
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                found |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                found.add(node.module.split(".")[0])
    third_party = {aliases.get(m, m) for m in found - set(sys.stdlib_module_names) - local}
    text = (ROOT / "requirements.txt").read_text() + (ROOT / "requirements-dev.txt").read_text()
    listed = {line.split(">")[0].split("=")[0].strip().lower()
              for line in text.splitlines() if line.strip() and not line.startswith(("#", "-r"))}
    assert third_party <= listed, f"not in requirements: {third_party - listed}"


def test_no_shap_and_no_extra_libraries():
    text = (ROOT / "requirements.txt").read_text().lower()
    assert "shap" not in text
    assert {l.split(">")[0] for l in text.split() if ">=" in l} == {
        "pandas", "numpy", "scikit-learn", "joblib", "streamlit", "plotly"}


def test_documentation_files_and_sections_exist():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for heading in ["Introduction", "Problem Statement", "Objectives", "Technology Stack",
                    "Dataset Description", "Machine Learning Algorithms", "Project Modules",
                    "Folder Structure", "Installation", "How to Run", "Model Evaluation Results",
                    "Limitations"]:
        assert f"## {heading}" in readme, heading
    assert "educational prototype" in readme.lower()
    assert (ROOT / "PROJECT_OVERVIEW.md").exists()


def test_readme_results_match_saved_reports():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    comparison = pd.read_csv(ROOT / "reports" / "model_comparison.csv")
    for _, row in comparison.iterrows():
        for col in ["test_accuracy", "test_precision", "test_recall", "test_f1"]:
            assert f"{row[col]:.4f}" in readme, (row["model"], col)


def test_predict_sample_script_runs():
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "predict_sample.py")],
                         capture_output=True, text=True, cwd=ROOT, timeout=120)
    assert out.returncode == 0, out.stderr
    assert "Random Forest" in out.stdout and ("yes" in out.stdout or "no" in out.stdout)
