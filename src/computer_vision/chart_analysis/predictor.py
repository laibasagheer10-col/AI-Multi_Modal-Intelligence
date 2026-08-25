import os
from pathlib import Path
import numpy as np
import tensorflow as tf
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
MODEL_PATH = BASE_DIR / "models" / "chart_classifier" / "chart_classifier.keras"

SELECTED_CLASSES = [
    "alluvial_diagram_plain_chart_01",
    "alluvial_diagram_01_dark",
    "bump_chart_09",
    "bump_chart_13",
    "horizontal_group_bar_chart_03"
]

class ChartPredictor:
    def __init__(self, model_path: Path = MODEL_PATH, default_threshold: float = 0.60):
        self.model_path = Path(model_path)
        self.default_threshold = default_threshold
        self.model = None
        if self.model_path.exists():
            self.model = tf.keras.models.load_model(str(self.model_path))

    def predict_chart_file(self, path, confidence_threshold=None):
        """
        Validate file existence and predict chart type from a file path.
        Supported formats: PNG, JPG, JPEG, WEBP.
        """
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"Image file not found: {file_path}")
            
        suffix = file_path.suffix.lower()
        if suffix not in [".png", ".jpg", ".jpeg", ".webp"]:
            raise ValueError(f"Unsupported image file format: {suffix}")
            
        return self.predict_chart(file_path, confidence_threshold=confidence_threshold)

    def predict_chart(self, image, confidence_threshold=None):
        """
        Predict the chart type for the given image.
        Args:
            image: Can be a filepath (str or Path) or a numpy array (OpenCV image).
            confidence_threshold: Configurable confidence threshold (heuristics-based usability cutoff).
        Returns:
            Dict containing prediction label, confidence, and class probabilities.
        """
        if confidence_threshold is None:
            confidence_threshold = self.default_threshold

        if self.model is None:
            # Try reloading in case it was created after initialization
            if self.model_path.exists():
                self.model = tf.keras.models.load_model(str(self.model_path))
            else:
                raise RuntimeError(f"Chart classification model not loaded. Check model path: {self.model_path}")

        # Load and preprocess image
        if isinstance(image, (str, Path)):
            img = Image.open(image).convert("RGB")
            img = img.resize((224, 224))
            img_array = np.array(img, dtype=np.float32)
        elif isinstance(image, np.ndarray):
            # OpenCV stores image in BGR, convert to RGB
            import cv2
            if image.ndim == 2:
                img_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            elif image.shape[2] == 4:
                img_rgb = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
            else:
                img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            img_resized = cv2.resize(img_rgb, (224, 224))
            img_array = img_resized.astype(np.float32)
        else:
            raise TypeError("Image must be a filepath (str/Path) or numpy array")

        # MobileNetV2 expects input batch format: (1, 224, 224, 3)
        img_batch = np.expand_dims(img_array, axis=0)
        
        # Apply preprocessing layer scaling (MobileNetV2 scale: -1 to 1)
        img_preprocessed = tf.keras.applications.mobilenet_v2.preprocess_input(img_batch)
        
        # Predict
        preds = self.model.predict(img_preprocessed, verbose=0)[0]
        
        pred_idx = np.argmax(preds)
        confidence = float(preds[pred_idx])
        
        probabilities = {SELECTED_CLASSES[i]: float(preds[i]) for i in range(len(SELECTED_CLASSES))}
        
        # Handle low confidence threshold
        if confidence < confidence_threshold:
            pred_class = "uncertain"
        else:
            pred_class = SELECTED_CLASSES[pred_idx]
        
        return {
            "chart_type": pred_class,
            "confidence": confidence,
            "probabilities": probabilities
        }
