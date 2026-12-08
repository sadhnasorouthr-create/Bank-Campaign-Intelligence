"""Bulk prediction helpers: read an uploaded CSV, validate it, score it.

Kept free of Streamlit so it is easy to test. Scoring reuses
``BankCampaignPredictor`` (the saved Random Forest pipeline), so the same
preprocessing as training is applied.
"""
import pandas as pd

from .predict import BankCampaignPredictor


class BulkInputError(ValueError):
    """Raised with a clear, user-friendly message when the uploaded file is not usable."""


def read_csv(file) -> pd.DataFrame:
    """Read an uploaded CSV (path or file-like object). Raises BulkInputError if it can't be read."""
    try:
        df = pd.read_csv(file)
    except pd.errors.EmptyDataError:
        raise BulkInputError("The uploaded file is empty.")
    except UnicodeDecodeError:
        raise BulkInputError("The file could not be read as text. Please upload a valid CSV file.")
    except pd.errors.ParserError:
        raise BulkInputError("The file is not a valid CSV (it could not be parsed).")
    if df.empty:
        raise BulkInputError("The CSV has column headers but no customer rows.")
    return df


def missing_columns(df: pd.DataFrame, required: list) -> list:
    return [c for c in required if c not in df.columns]


def predict_bulk(df: pd.DataFrame, predictor: BankCampaignPredictor) -> pd.DataFrame:
    """Return the uploaded data (all original columns) plus prediction columns.

    Extra columns (e.g. ``duration``) are kept in the output but not used by the model.
    """
    missing = missing_columns(df, predictor.feature_names)
    if missing:
        raise BulkInputError("Missing required column(s): " + ", ".join(missing))
    try:
        scored = predictor.predict(df[predictor.feature_names])
    except ValueError as exc:  # e.g. text in a numeric column
        raise BulkInputError(str(exc))
    result = df.copy()
    result["prediction"] = scored["prediction_label"].map({"yes": "Yes", "no": "No"}).values
    result["subscription_probability"] = scored["subscription_probability"].values
    return result


def summarize(result: pd.DataFrame) -> dict:
    total = len(result)
    yes = int((result["prediction"] == "Yes").sum())
    return {"total": total, "yes": yes, "no": total - yes,
            "yes_percent": round(100 * yes / total, 1) if total else 0.0}
