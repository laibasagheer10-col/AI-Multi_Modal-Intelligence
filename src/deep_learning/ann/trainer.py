from typing import Dict, Any, Tuple, List, Optional, Callable
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from src.deep_learning.ann.model import build_ann_model, build_custom_ann_model


class StreamlitTrainingCallback(tf.keras.callbacks.Callback):
    """
    Keras callback that reports progress and current epoch metrics to a Streamlit callback function.
    """
    def __init__(self, total_epochs: int, on_epoch_end_callback: Optional[Callable[[int, int, Dict[str, float]], None]] = None):
        super().__init__()
        self.total_epochs = total_epochs
        self.on_epoch_end_callback = on_epoch_end_callback

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, float]] = None):
        logs = logs or {}
        if self.on_epoch_end_callback:
            try:
                self.on_epoch_end_callback(epoch + 1, self.total_epochs, logs)
            except Exception:
                pass


def train_custom_ann(
    model: tf.keras.Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 30,
    batch_size: int = 32,
    progress_callback: Optional[Callable[[int, int, Dict[str, float]], None]] = None,
) -> Tuple[tf.keras.Model, Dict[str, list]]:
    """
    Fits the custom ANN model with validation tracking and real-time progress callbacks.
    """
    callbacks = []
    if progress_callback is not None:
        callbacks.append(StreamlitTrainingCallback(total_epochs=epochs, on_epoch_end_callback=progress_callback))

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=0,
    )

    return model, history.history


def evaluate_custom_ann(
    model: tf.keras.Model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    problem_type: str = "classification",
    target_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Evaluates trained custom ANN on held-out test data.
    Computes comprehensive classification and regression metrics.
    """
    preds_raw = model.predict(X_test, verbose=0)

    if problem_type.lower() == "classification":
        if preds_raw.shape[1] == 1:
            y_probs = preds_raw.flatten()
            y_pred = (y_probs >= 0.5).astype(int)
        else:
            y_probs = preds_raw
            y_pred = np.argmax(preds_raw, axis=1)

        unique_classes = np.unique(y_test)
        is_multiclass = len(unique_classes) > 2
        avg_mode = "weighted" if is_multiclass else "binary"

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, average=avg_mode, zero_division=0))
        rec = float(recall_score(y_test, y_pred, average=avg_mode, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, average=avg_mode, zero_division=0))
        cm = confusion_matrix(y_test, y_pred).tolist()

        # Compute ROC-AUC where possible
        roc_auc_val = None
        try:
            if not is_multiclass and preds_raw.shape[1] == 1 and len(unique_classes) == 2:
                roc_auc_val = float(roc_auc_score(y_test, y_probs))
            elif is_multiclass and preds_raw.shape[1] > 1:
                roc_auc_val = float(roc_auc_score(y_test, y_probs, multi_class="ovr", average="weighted"))
        except Exception:
            roc_auc_val = None

        labels_list = [int(i) for i in range(len(target_names))] if target_names else None
        report = classification_report(
            y_test,
            y_pred,
            labels=labels_list,
            target_names=target_names,
            zero_division=0,
            output_dict=True,
        )

        return {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "roc_auc": round(roc_auc_val, 4) if roc_auc_val is not None else None,
            "confusion_matrix": cm,
            "classification_report": report,
            "predictions_raw": preds_raw,
            "y_pred": y_pred,
            "y_test": y_test,
        }
    else:
        y_pred = preds_raw.flatten()
        y_true = np.array(y_test).flatten()
        mae = float(mean_absolute_error(y_true, y_pred))
        mse = float(mean_squared_error(y_true, y_pred))
        rmse = float(np.sqrt(mse))
        r2 = float(r2_score(y_true, y_pred))
        residuals = (y_true - y_pred).tolist()

        return {
            "mae": round(mae, 4),
            "mse": round(mse, 4),
            "rmse": round(rmse, 4),
            "r2_score": round(r2, 4),
            "y_pred": y_pred.tolist(),
            "y_test": y_true.tolist(),
            "residuals": residuals,
        }


def train_ann(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 30,
    batch_size: int = 32,
    optimizer_name: str = "adam",
) -> Tuple[tf.keras.Model, Dict[str, list]]:
    """
    Trains standard baseline ANN model with validation tracking.
    """
    input_dim = X_train.shape[1]
    is_multiclass = len(np.unique(y_train)) > 2
    output_dim = len(np.unique(y_train)) if is_multiclass else 1
    output_act = "softmax" if is_multiclass else "sigmoid"

    model = build_ann_model(
        input_dim=input_dim,
        output_dim=output_dim,
        output_activation=output_act,
        optimizer_name=optimizer_name,
    )

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        verbose=0,
    )

    return model, history.history


def compare_ann_optimizers(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    optimizers: list = ["sgd", "adam", "rmsprop"],
    epochs: int = 25,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, list]]]:
    """
    Compares SGD, Adam, and RMSprop optimizers on ANN training.
    """
    comparison_results = []
    all_histories = {}

    for opt in optimizers:
        model, history = train_ann(
            X_train, y_train, X_val, y_val, epochs=epochs, optimizer_name=opt
        )
        all_histories[opt] = history

        final_loss = round(float(history["loss"][-1]), 4)
        final_val_loss = round(float(history["val_loss"][-1]), 4) if "val_loss" in history else final_loss
        final_acc = round(float(history["accuracy"][-1]), 4) if "accuracy" in history else 0.0
        final_val_acc = round(float(history["val_accuracy"][-1]), 4) if "val_accuracy" in history else 0.0

        comparison_results.append({
            "Optimizer": opt.upper(),
            "Train_Loss": final_loss,
            "Val_Loss": final_val_loss,
            "Train_Accuracy": final_acc,
            "Val_Accuracy": final_val_acc,
        })

    comp_df = pd.DataFrame(comparison_results)
    return comp_df, all_histories
