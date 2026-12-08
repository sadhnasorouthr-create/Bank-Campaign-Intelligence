"""Central configuration for the project.

Every column name, path and training setting lives here so that training and
prediction can never drift apart. Column names below come directly from the
real ``bank.csv`` file (17 columns, 16 features + 1 target).
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "bank.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

MODEL_FILENAME = "best_model.joblib"
METADATA_FILENAME = "model_metadata.json"
FEATURE_SCHEMA_FILENAME = "feature_names.json"

# ---------------------------------------------------------------- target
TARGET_COLUMN = "deposit"
TARGET_MAPPING = {"no": 0, "yes": 1}   # 1 = customer subscribed to term deposit
POSITIVE_LABEL = 1

# ------------------------------------------------------------- features
# `duration` (last call length) is only known AFTER the call ends, so it can't
# be used to decide whom to call. Your original notebook already dropped it;
# we keep that decision to avoid target leakage.
LEAKAGE_COLUMNS = ["duration"]

NUMERIC_FEATURES = ["age", "balance", "day", "campaign", "pdays", "previous"]
CATEGORICAL_FEATURES = [
    "job", "marital", "education", "default", "housing",
    "loan", "contact", "month", "poutcome",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Every column expected in the raw CSV.
RAW_COLUMNS = FEATURE_COLUMNS + LEAKAGE_COLUMNS + [TARGET_COLUMN]

# --------------------------------------------------------------- training
TEST_SIZE = 0.2
RANDOM_STATE = 42
CV_FOLDS = 5
# Best model is chosen on cross-validation F1 measured on the TRAINING split
# only, so the test set is never used for model selection.
SELECTION_METRIC = "f1"
