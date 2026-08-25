from typing import Dict, Any, Optional, List
import numpy as np
import pandas as pd
import tensorflow as tf


def predict_tabular(model: tf.keras.Model, input_data: np.ndarray) -> np.ndarray:
    """
    Reusable inference function for tabular data predictions using trained ANN model.
    Compatible with future FastAPI / React dashboard.
    """
    if input_data.ndim == 1:
        input_data = np.expand_dims(input_data, axis=0)

    predictions = model.predict(input_data, verbose=0)
    if predictions.shape[1] == 1:
        return (predictions > 0.5).astype(int).flatten()
    return np.argmax(predictions, axis=1)


def predict_custom_ann_single(
    model: tf.keras.Model,
    input_dict: Dict[str, Any],
    feature_names: List[str],
    preprocessor: Any,
    problem_type: str = "classification",
    label_encoder: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Performs inference on a single sample input dictionary using fitted preprocessor and trained ANN.
    """
    sample_df = pd.DataFrame([input_dict])[feature_names]
    sample_proc = preprocessor.transform(sample_df)

    if hasattr(sample_proc, "toarray"):
        sample_proc = sample_proc.toarray()

    raw_preds = model.predict(sample_proc, verbose=0)

    if problem_type.lower() == "classification":
        if raw_preds.shape[1] == 1:
            p_val = float(raw_preds[0][0])
            pred_class_idx = 1 if p_val >= 0.5 else 0
            if label_encoder is not None and len(label_encoder.classes_) == 2:
                cls_0 = str(label_encoder.classes_[0])
                cls_1 = str(label_encoder.classes_[1])
                decoded_class = cls_1 if pred_class_idx == 1 else cls_0
                probs = {cls_1: round(p_val * 100, 2), cls_0: round((1.0 - p_val) * 100, 2)}
            else:
                decoded_class = str(pred_class_idx)
                probs = {"Class 1": round(p_val * 100, 2), "Class 0": round((1.0 - p_val) * 100, 2)}
        else:
            p_vec = raw_preds[0]
            pred_class_idx = int(np.argmax(p_vec))
            if label_encoder is not None and len(label_encoder.classes_) == len(p_vec):
                decoded_class = str(label_encoder.classes_[pred_class_idx])
                probs = {str(c): round(float(p) * 100, 2) for c, p in zip(label_encoder.classes_, p_vec)}
            else:
                decoded_class = str(pred_class_idx)
                probs = {f"Class {i}": round(float(p) * 100, 2) for i, p in enumerate(p_vec)}

        return {
            "prediction": decoded_class,
            "raw_prediction": raw_preds,
            "probabilities": probs,
        }
    else:
        pred_num = float(raw_preds[0][0])
        return {
            "prediction": round(pred_num, 4),
            "raw_prediction": pred_num,
        }
