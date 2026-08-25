from typing import Dict, Any
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    classification_report,
)


def evaluate_classification(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray = None,
) -> Dict[str, Any]:
    """
    Evaluates classification model using Accuracy, Precision, Recall, F1, Confusion Matrix, & ROC-AUC.
    """
    is_multiclass = len(np.unique(y_true)) > 2
    average_strategy = "weighted" if is_multiclass else "binary"

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average=average_strategy, zero_division=0))
    rec = float(recall_score(y_true, y_pred, average=average_strategy, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average=average_strategy, zero_division=0))
    cm = confusion_matrix(y_true, y_pred).tolist()

    roc_auc = None
    if y_proba is not None:
        try:
            if not is_multiclass and y_proba.ndim == 2 and y_proba.shape[1] == 2:
                roc_auc = float(roc_auc_score(y_true, y_proba[:, 1]))
            elif is_multiclass:
                roc_auc = float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted"))
        except Exception:
            roc_auc = None

    report = classification_report(y_true, y_pred, zero_division=0, output_dict=True)

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "confusion_matrix": cm,
        "classification_report": report,
    }
