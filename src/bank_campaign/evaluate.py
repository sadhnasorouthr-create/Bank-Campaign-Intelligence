"""Model evaluation helpers."""
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from . import config


def compute_metrics(y_true, y_pred, y_proba=None) -> dict:
    """Accuracy, precision, recall, F1 (positive class = subscribed), confusion matrix."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label=config.POSITIVE_LABEL, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=config.POSITIVE_LABEL, zero_division=0),
        "f1": f1_score(y_true, y_pred, pos_label=config.POSITIVE_LABEL, zero_division=0),
        "confusion_matrix": {
            "labels_order": ["no (0)", "yes (1)"],
            "matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
            "true_negative": int(tn), "false_positive": int(fp),
            "false_negative": int(fn), "true_positive": int(tp),
        },
        "classification_report": classification_report(
            y_true, y_pred, target_names=["no", "yes"], output_dict=True, zero_division=0
        ),
    }
    if y_proba is not None:
        metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
    return metrics
