"""Prediction using the saved pipeline (same preprocessing as training)."""
from pathlib import Path
from typing import Union

import joblib
import pandas as pd
import sklearn

from . import config
from .utils import get_logger, load_json

logger = get_logger(__name__)


class BankCampaignPredictor:
    """Loads the saved pipeline, metadata and input schema once."""

    def __init__(self, models_dir: Path = config.MODELS_DIR):
        models_dir = Path(models_dir)
        model_path = models_dir / config.MODEL_FILENAME
        if not model_path.exists():
            raise FileNotFoundError(f"{model_path} not found. Run `python scripts/train_model.py` first.")
        self.pipeline = joblib.load(model_path)
        self.metadata = load_json(models_dir / config.METADATA_FILENAME)
        self.schema = load_json(models_dir / config.FEATURE_SCHEMA_FILENAME)
        self.feature_names = self.schema["input_feature_names"]

        trained_with = self.metadata["library_versions"]["scikit-learn"]
        if trained_with != sklearn.__version__:
            logger.warning("Model trained with scikit-learn %s, running %s. Retrain if results look odd.",
                           trained_with, sklearn.__version__)

    def validate_input(self, data: Union[dict, pd.DataFrame]) -> pd.DataFrame:
        df = pd.DataFrame([data]) if isinstance(data, dict) else data.copy()

        missing = [c for c in self.feature_names if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required input columns: {missing}")

        extra = [c for c in df.columns if c not in self.feature_names]
        if extra:
            logger.warning("Ignoring columns not used by the model: %s", extra)
        df = df[self.feature_names]  # enforce training column set/order

        for col in self.schema["numeric_features"]:
            converted = pd.to_numeric(df[col], errors="coerce")
            if converted.isna().sum() > df[col].isna().sum():
                raise ValueError(f"Column '{col}' must be numeric.")
            df[col] = converted

        for col, allowed in self.schema["categorical_features"].items():
            unseen = set(df[col].dropna().astype(str)) - set(allowed)
            if unseen:
                logger.warning("Unseen category in '%s': %s (encoded as all-zero)", col, sorted(unseen))
        return df

    def predict(self, data: Union[dict, pd.DataFrame]) -> pd.DataFrame:
        df = self.validate_input(data)
        proba = self.pipeline.predict_proba(df)[:, 1]
        pred = self.pipeline.predict(df)
        return pd.DataFrame({
            "prediction": pred,
            "prediction_label": ["yes" if p == 1 else "no" for p in pred],
            "subscription_probability": proba.round(4),
        }, index=df.index)
