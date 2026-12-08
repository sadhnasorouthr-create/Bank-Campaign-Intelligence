"""Reusable preprocessing pipeline.

The preprocessor is a scikit-learn ``ColumnTransformer`` that is placed
*inside* the same ``Pipeline`` as the classifier. It is therefore:

* fitted on training data only (no leakage into the test set), and
* saved together with the model, so prediction applies exactly the same steps.

Improvement over the original notebook: nominal columns (job, marital, month,
...) are one-hot encoded rather than ``LabelEncoder``-ed. Label encoding makes
up an order (e.g. job 'admin.'=0 < 'technician'=9) that is meaningless for
Logistic Regression.
"""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline([
        # The training data has no missing values; the imputers only make the
        # saved pipeline robust to incomplete rows at prediction time.
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, config.NUMERIC_FEATURES),
            ("cat", categorical_pipeline, config.CATEGORICAL_FEATURES),
        ],
        remainder="drop",  # anything else (e.g. 'duration') is ignored
        verbose_feature_names_out=False,
    )


def build_model_pipeline(classifier) -> Pipeline:
    """Preprocessor + classifier as one object."""
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", classifier),
    ])
