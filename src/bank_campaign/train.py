"""End-to-end training: load -> validate -> split -> CV -> evaluate -> save."""
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

from . import __version__, config
from .data_loader import (
    build_data_quality_report,
    load_raw_data,
    prepare_features_and_target,
    validate_raw_data,
)
from .evaluate import compute_metrics
from .models import get_candidate_models
from .preprocessing import build_model_pipeline
from .utils import get_logger, save_json, sha256_of_file

logger = get_logger(__name__)

CV_SCORING = {"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1"}


def build_feature_schema(X_train: pd.DataFrame) -> dict:
    """Expected input for prediction, derived from the training data only."""
    numeric = {
        c: {"dtype": str(X_train[c].dtype), "min": float(X_train[c].min()), "max": float(X_train[c].max())}
        for c in config.NUMERIC_FEATURES
    }
    categorical = {c: sorted(X_train[c].astype(str).unique().tolist()) for c in config.CATEGORICAL_FEATURES}
    return {
        "input_feature_names": config.FEATURE_COLUMNS,
        "numeric_features": numeric,
        "categorical_features": categorical,
        "excluded_columns": {
            "leakage_columns": config.LEAKAGE_COLUMNS,
            "target_column": config.TARGET_COLUMN,
        },
    }


def run_training(
    data_path: Path = config.RAW_DATA_PATH,
    models_dir: Path = config.MODELS_DIR,
    reports_dir: Path = config.REPORTS_DIR,
) -> dict:
    models_dir, reports_dir = Path(models_dir), Path(reports_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load + validate + data quality report ---------------------------
    df = load_raw_data(data_path)
    validate_raw_data(df)
    quality = build_data_quality_report(df)
    save_json(quality, reports_dir / "data_quality_report.json")
    logger.info("Missing values: %s | duplicates: %s", quality["total_missing_values"], quality["duplicate_rows"])

    X, y = prepare_features_and_target(df)

    # 2. One consistent, stratified split used for ALL models ------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y
    )
    logger.info("Train: %s rows | Test: %s rows", len(X_train), len(X_test))

    # 3. Cross-validate on train, then evaluate once on test -------------
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    results, fitted = [], {}
    for name, clf in get_candidate_models().items():
        logger.info("Training %s ...", name)
        pipe = build_model_pipeline(clf)

        cv_res = cross_validate(clone(pipe), X_train, y_train, cv=cv, scoring=CV_SCORING, n_jobs=1)
        cv_means = {f"cv_{m}": float(cv_res[f"test_{m}"].mean()) for m in CV_SCORING}

        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]
        test_metrics = compute_metrics(y_test, y_pred, y_proba)

        fitted[name] = pipe
        results.append({"model": name, **cv_means, "test_metrics": test_metrics})
        logger.info("  CV F1=%.4f | Test acc=%.4f prec=%.4f rec=%.4f f1=%.4f",
                    cv_means["cv_f1"], test_metrics["accuracy"], test_metrics["precision"],
                    test_metrics["recall"], test_metrics["f1"])

    # 4. Select best model using CV score (not the test set) -------------
    sel_key = f"cv_{config.SELECTION_METRIC}"
    best = max(results, key=lambda r: r[sel_key])
    best_name, best_pipe = best["model"], fitted[best["model"]]
    logger.info("Best model (by %s): %s", sel_key, best_name)

    # 5. Reports ----------------------------------------------------------
    comparison = pd.DataFrame([{
        "model": r["model"],
        "cv_accuracy": r["cv_accuracy"], "cv_precision": r["cv_precision"],
        "cv_recall": r["cv_recall"], "cv_f1": r["cv_f1"],
        "test_accuracy": r["test_metrics"]["accuracy"], "test_precision": r["test_metrics"]["precision"],
        "test_recall": r["test_metrics"]["recall"], "test_f1": r["test_metrics"]["f1"],
        "test_roc_auc": r["test_metrics"]["roc_auc"],
        "selected": r["model"] == best_name,
    } for r in results]).round(4)
    comparison.to_csv(reports_dir / "model_comparison.csv", index=False)
    save_json({r["model"]: r["test_metrics"] for r in results}, reports_dir / "evaluation_metrics.json")
    save_json({r["model"]: r["test_metrics"]["confusion_matrix"] for r in results},
              reports_dir / "confusion_matrices.json")

    # 6. Save model (preprocessing included), schema and metadata --------
    model_path = models_dir / config.MODEL_FILENAME
    joblib.dump(best_pipe, model_path, compress=3)  # compressed: fully grown forests are large

    schema = build_feature_schema(X_train)
    save_json(schema, models_dir / config.FEATURE_SCHEMA_FILENAME)

    metadata = {
        "project": "Bank Campaign Intelligence System",
        "phase": 1,
        "package_version": __version__,
        "model_name": best_name,
        "model_file": config.MODEL_FILENAME,
        "pipeline_steps": [name for name, _ in best_pipe.steps],
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "library_versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
        },
        "dataset": {
            "file": Path(data_path).name,
            "sha256": sha256_of_file(Path(data_path)),
            "rows_raw": quality["n_rows"],
            "rows_used": int(len(X)),
            "duplicates_dropped": quality["n_rows"] - int(len(X)),
        },
        "target": {
            "column": config.TARGET_COLUMN,
            "mapping": config.TARGET_MAPPING,
            "positive_class": "yes (customer subscribes to term deposit)",
        },
        "features": {
            "numeric": config.NUMERIC_FEATURES,
            "categorical": config.CATEGORICAL_FEATURES,
            "excluded_to_avoid_leakage": config.LEAKAGE_COLUMNS,
        },
        "split": {
            "test_size": config.TEST_SIZE, "random_state": config.RANDOM_STATE, "stratified": True,
            "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
        },
        "model_selection": {
            "method": f"{config.CV_FOLDS}-fold stratified CV on the training split",
            "metric": sel_key,
            "all_models_cv_scores": {r["model"]: round(r[sel_key], 4) for r in results},
        },
        "test_metrics": {k: v for k, v in best["test_metrics"].items() if k != "classification_report"},
    }
    save_json(metadata, models_dir / config.METADATA_FILENAME)

    logger.info("Saved model -> %s", model_path)
    return {"best_model": best_name, "comparison": comparison, "metadata": metadata}
