"""Data layer for the Streamlit dashboard (pure pandas, no Streamlit/Plotly).

Everything shown on the Home Dashboard is computed here from the real
``bank.csv`` and the real saved artifacts in ``models/`` and ``reports/``.
Nothing is hard-coded or estimated. Keeping this layer free of UI imports
makes it unit-testable on its own.
"""
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from . import config
from .utils import load_json


def load_dashboard_dataset(path: Path = config.RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw dataset exactly as it is on disk (read-only)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}. Place bank.csv in data/raw/.")
    return pd.read_csv(path)


def load_model_metadata(models_dir: Path = config.MODELS_DIR) -> dict:
    path = Path(models_dir) / config.METADATA_FILENAME
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python scripts/train_model.py` first.")
    return load_json(path)


def load_feature_schema(models_dir: Path = config.MODELS_DIR) -> dict:
    path = Path(models_dir) / config.FEATURE_SCHEMA_FILENAME
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python scripts/train_model.py` first.")
    return load_json(path)


def load_model_comparison(reports_dir: Path = config.REPORTS_DIR) -> Optional[pd.DataFrame]:
    """Saved model comparison table, or None if the report is absent."""
    path = Path(reports_dir) / "model_comparison.csv"
    return pd.read_csv(path) if path.exists() else None


def dataset_summary(df: pd.DataFrame) -> dict:
    """Headline numbers for the KPI cards."""
    target_counts = df[config.TARGET_COLUMN].value_counts()
    n = int(len(df))
    yes = int(target_counts.get("yes", 0))
    no = int(target_counts.get("no", 0))
    return {
        "n_records": n,
        "n_columns": int(df.shape[1]),
        "n_features": len(config.FEATURE_COLUMNS),
        "n_numeric": len(config.NUMERIC_FEATURES),
        "n_categorical": len(config.CATEGORICAL_FEATURES),
        "target_counts": {"no": no, "yes": yes},
        "yes_rate_pct": round(yes / n * 100, 2) if n else 0.0,
        "no_rate_pct": round(no / n * 100, 2) if n else 0.0,
        "excluded_features": list(config.LEAKAGE_COLUMNS),
    }


def category_counts(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Counts for one column, sorted descending, with a percentage column."""
    if column not in df.columns:
        raise KeyError(f"Column '{column}' not found in dataset.")
    counts = df[column].value_counts().rename_axis(column).reset_index(name="count")
    counts["percent"] = (counts["count"] / counts["count"].sum() * 100).round(2)
    return counts


def age_summary(df: pd.DataFrame) -> Dict[str, float]:
    age = df["age"]
    return {"min": int(age.min()), "max": int(age.max()),
            "mean": round(float(age.mean()), 2), "median": float(age.median())}


def model_overview(metadata: dict) -> dict:
    """Pull only values that actually exist in the saved metadata.

    Missing keys come back as None so the UI can show 'Not available'
    instead of inventing a number.
    """
    tm = metadata.get("test_metrics") or {}
    cm = tm.get("confusion_matrix") or {}
    selection = metadata.get("model_selection") or {}
    split = metadata.get("split") or {}
    return {
        "model_name": metadata.get("model_name"),
        "trained_at_utc": metadata.get("trained_at_utc"),
        "accuracy": tm.get("accuracy"),
        "precision": tm.get("precision"),
        "recall": tm.get("recall"),
        "f1": tm.get("f1"),
        "roc_auc": tm.get("roc_auc"),
        "confusion_matrix": cm.get("matrix"),
        "selection_method": selection.get("method"),
        "selection_metric": selection.get("metric"),
        "cv_scores": selection.get("all_models_cv_scores"),
        "train_rows": split.get("train_rows"),
        "test_rows": split.get("test_rows"),
        "library_versions": metadata.get("library_versions"),
    }


# ------------------------------------------------------------------ Phase 5
METRICS = ["accuracy", "precision", "recall", "f1"]


def performance_table(comparison: pd.DataFrame) -> pd.DataFrame:
    """Test-set Accuracy/Precision/Recall/F1 per model, straight from reports/model_comparison.csv."""
    table = comparison[["model"] + [f"test_{m}" for m in METRICS]].copy()
    table.columns = ["Model", "Accuracy", "Precision", "Recall", "F1-score"]
    return table.reset_index(drop=True)


def feature_importance(pipeline) -> pd.DataFrame:
    """Random Forest importances from the saved pipeline.

    Returns one row per encoded feature (``feature``) with its importance and the
    original input column it came from (``original``). Importances sum to 1.
    """
    names = list(pipeline.named_steps["preprocessor"].get_feature_names_out())
    importances = pipeline.named_steps["classifier"].feature_importances_
    if len(names) != len(importances):
        raise ValueError("Feature names and importances do not match the saved model.")

    def original_column(name: str) -> str:
        for col in config.CATEGORICAL_FEATURES:  # one-hot names look like "job_admin."
            if name.startswith(col + "_"):
                return col
        return name  # numeric features keep their own name

    df = pd.DataFrame({"feature": names, "importance": importances})
    df["original"] = df["feature"].map(original_column)
    return df.sort_values("importance", ascending=False).reset_index(drop=True)


def importance_by_original_feature(importance: pd.DataFrame) -> pd.DataFrame:
    """Add up the one-hot columns so each of the 15 input features gets one score."""
    out = importance.groupby("original", as_index=False)["importance"].sum()
    return out.sort_values("importance", ascending=False).reset_index(drop=True)


# ------------------------------------------------------------------ Phase 6
def subscription_rate_by_feature(df: pd.DataFrame, column: str, bins: int = 8) -> pd.DataFrame:
    """Subscription rate (% 'yes') for each value/range of one input feature.

    Categorical features: one row per category. Numeric features: split into up to
    ``bins`` equal-sized groups. Columns: group, customers, subscribed, rate_pct.
    """
    if column not in config.FEATURE_COLUMNS:
        raise KeyError(f"'{column}' is not a model input feature.")
    data = df[[column, config.TARGET_COLUMN]].copy()
    data["subscribed"] = (data[config.TARGET_COLUMN] == "yes").astype(int)
    if column in config.NUMERIC_FEATURES:
        groups = pd.qcut(data[column], q=bins, duplicates="drop", precision=0)
        order = list(groups.cat.categories.astype(str))
        data["group"] = groups.astype(str)
    else:
        data["group"] = data[column].astype(str)
        order = None
    out = data.groupby("group", as_index=False).agg(customers=("subscribed", "size"),
                                                    subscribed=("subscribed", "sum"))
    out["rate_pct"] = (out["subscribed"] / out["customers"] * 100).round(2)
    if order is not None:  # keep numeric ranges in their natural order
        out["group"] = pd.Categorical(out["group"], categories=order, ordered=True)
        out = out.sort_values("group")
    else:
        out = out.sort_values("rate_pct", ascending=False)
    return out.reset_index(drop=True).astype({"group": str})
