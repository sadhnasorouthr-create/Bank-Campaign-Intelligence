import pandas as pd
import pytest

from bank_campaign import config
from bank_campaign.data_loader import (
    load_raw_data, prepare_features_and_target, validate_raw_data,
)
from bank_campaign.predict import BankCampaignPredictor
from bank_campaign.preprocessing import build_preprocessor
from bank_campaign.train import run_training


@pytest.fixture(scope="module")
def raw():
    return load_raw_data()


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    base = tmp_path_factory.mktemp("out")
    out = run_training(models_dir=base / "models", reports_dir=base / "reports")
    return base, out


def test_dataset_columns_and_target(raw):
    validate_raw_data(raw)
    X, y = prepare_features_and_target(raw)
    assert list(X.columns) == config.FEATURE_COLUMNS
    assert set(y.unique()) == {0, 1}


def test_no_leakage_columns_in_features(raw):
    X, _ = prepare_features_and_target(raw)
    assert "duration" not in X.columns and config.TARGET_COLUMN not in X.columns


def test_preprocessor_handles_unseen_category_and_ignores_extra_columns(raw):
    X, _ = prepare_features_and_target(raw)
    pre = build_preprocessor().fit(X.iloc[:2000])
    row = X.iloc[[0]].copy()
    row["job"] = "astronaut"      # never seen in training
    row["duration"] = 999         # must be ignored
    out = pre.transform(row)
    assert not pd.isna(out).any()
    assert out.shape[1] == len(pre.get_feature_names_out())


def test_training_outputs_exist_and_metrics_are_real(trained):
    base, out = trained
    for f in ["best_model.joblib", "model_metadata.json", "feature_names.json"]:
        assert (base / "models" / f).exists()
    comp = out["comparison"]
    assert set(comp["model"]) == {"Logistic Regression", "Decision Tree", "Random Forest"}
    assert comp["test_accuracy"].between(0.5, 1).all()
    assert comp["selected"].sum() == 1


def test_saved_pipeline_predicts_consistently(trained, raw):
    base, _ = trained
    predictor = BankCampaignPredictor(base / "models")
    X, _ = prepare_features_and_target(raw)
    res = predictor.predict(X.head(5))
    assert len(res) == 5
    assert res["subscription_probability"].between(0, 1).all()
    # same input twice -> same output
    pd.testing.assert_frame_equal(res, predictor.predict(X.head(5)))


def test_prediction_rejects_missing_columns(trained):
    base, _ = trained
    predictor = BankCampaignPredictor(base / "models")
    with pytest.raises(ValueError):
        predictor.predict({"age": 30})
