from typing import Dict, Any
import numpy as np
import tensorflow as tf


def predict_image(model: tf.keras.Model, image_input: np.ndarray) -> Dict[str, Any]:
    """
    Reusable inference function for image prediction using trained CNN model.
    Compatible with future FastAPI / React dashboard.
    """
    if image_input.ndim == 3:
        image_input = np.expand_dims(image_input, axis=0)

    # Normalize if integer pixel values
    if image_input.max() > 1.0:
        image_input = image_input / 255.0

    predictions = model.predict(image_input, verbose=0)
    predicted_class = int(np.argmax(predictions[0]))
    confidence = float(np.max(predictions[0]))

    return {
        "predicted_class": predicted_class,
        "confidence": round(confidence, 4),
        "probabilities": [round(float(p), 4) for p in predictions[0]],
    }
