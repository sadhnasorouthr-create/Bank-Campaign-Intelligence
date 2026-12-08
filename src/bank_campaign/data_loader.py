"""Loading, validating and profiling the raw bank marketing data."""
from pathlib import Path
from typing import Tuple

import pandas as pd

from . import config
from .utils import get_logger

logger = get_logger(__name__)


def load_raw_data(path: Path = config.RAW_DATA_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}. Place bank.csv in data/raw/.")
    df = pd.read_csv(path)
    logger.info("Loaded %s rows x %s columns from %s", *df.shape, path.name)
    return df


def validate_raw_data(df: pd.DataFrame) -> None:
    """Hard checks - raise if the file is not the dataset we expect."""
    missing = [c for c in config.RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")

    unexpected = sorted(set(df[config.TARGET_COLUMN].dropna().unique()) - set(config.TARGET_MAPPING))
    if unexpected:
        raise ValueError(f"Unexpected target values in '{config.TARGET_COLUMN}': {unexpected}")
    if df[config.TARGET_COLUMN].isna().any():
        raise ValueError("Target column contains missing values.")


def build_data_quality_report(df: pd.DataFrame) -> dict:
    """Describe the data as it really is (nothing assumed)."""
    target_counts = df[config.TARGET_COLUMN].value_counts()
    categorical = {c: df[c].value_counts().to_dict() for c in config.CATEGORICAL_FEATURES}
    return {
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_values_per_column": {c: int(v) for c, v in df.isna().sum().items()},
        "total_missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "target_column": config.TARGET_COLUMN,
        "target_distribution": {k: int(v) for k, v in target_counts.items()},
        "target_distribution_pct": {k: round(float(v) * 100, 2)
                                    for k, v in df[config.TARGET_COLUMN].value_counts(normalize=True).items()},
        "numeric_summary": df[config.NUMERIC_FEATURES + config.LEAKAGE_COLUMNS].describe().round(3).to_dict(),
        "categorical_value_counts": categorical,
        "notes": [
            "'unknown' appears as a real category in job, education, contact and poutcome; "
            "it is kept as a category, not treated as a missing value.",
            "pdays == -1 means the client was not previously contacted.",
            "'duration' is excluded from modelling to avoid target leakage.",
        ],
        "pdays_minus_one_count": int((df["pdays"] == -1).sum()),
    }


def prepare_features_and_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Drop exact duplicates, drop leakage columns, encode the target.

    Only the *target* is encoded here (no | yes -> 0 | 1). All feature
    transformations live inside the sklearn pipeline so they are fitted on
    training data only.
    """
    n_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    if len(df) != n_before:
        logger.info("Dropped %s exact duplicate rows", n_before - len(df))

    y = df[config.TARGET_COLUMN].map(config.TARGET_MAPPING).astype(int)
    X = df[config.FEATURE_COLUMNS].copy()
    return X, y
