from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np

from src.computer_vision.vehicle_monitoring.config import (
    COCO_NAMES_PATH,
    CONFIDENCE_THRESHOLD,
    INPUT_SIZE,
    NMS_THRESHOLD,
    SUPPORTED_VEHICLE_CLASSES,
    YOLO_CONFIG_PATH,
    YOLO_WEIGHTS_PATH,
)


@dataclass(frozen=True)
class BoundingBox:
    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True)
class Detection:
    class_name: str
    confidence: float
    bbox: BoundingBox

    def to_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        result["confidence"] = float(self.confidence)
        return result


class VehicleDetector:
    """YOLOv3/OpenCV detector returning only supported vehicle detections."""

    def __init__(
        self,
        config_path: Path = YOLO_CONFIG_PATH,
        weights_path: Path = YOLO_WEIGHTS_PATH,
        names_path: Path = COCO_NAMES_PATH,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
        nms_threshold: float = NMS_THRESHOLD,
        input_size: Tuple[int, int] = INPUT_SIZE,
    ) -> None:
        self.config_path = Path(config_path)
        self.weights_path = Path(weights_path)
        self.names_path = Path(names_path)
        self.confidence_threshold = float(confidence_threshold)
        self.nms_threshold = float(nms_threshold)
        self.input_size = input_size
        self.classes = self._load_class_names()
        self.net, self.output_layers = self._load_model()

    def _load_class_names(self) -> List[str]:
        if not self.names_path.is_file():
            raise FileNotFoundError(f"COCO class file not found: {self.names_path}")
        with self.names_path.open("r", encoding="utf-8") as names_file:
            return [line.strip() for line in names_file if line.strip()]

    def _load_model(self):
        missing_paths = [
            path for path in (self.config_path, self.weights_path)
            if not path.is_file()
        ]
        if missing_paths:
            missing = ", ".join(str(path) for path in missing_paths)
            raise FileNotFoundError(f"YOLO model file(s) not found: {missing}")

        try:
            net = cv2.dnn.readNetFromDarknet(str(self.config_path), str(self.weights_path))
            layer_names = net.getLayerNames()
            unconnected_layers = net.getUnconnectedOutLayers()
            output_layers = [layer_names[index - 1] for index in unconnected_layers.flatten()]
        except Exception as exc:
            raise RuntimeError("Unable to load the YOLOv3 model with OpenCV DNN") from exc
        return net, output_layers

    @staticmethod
    def _validate_image(image: np.ndarray) -> None:
        if image is None:
            raise ValueError("image must not be None")
        if not isinstance(image, np.ndarray):
            raise TypeError("image must be a NumPy array")
        if image.size == 0:
            raise ValueError("image must not be empty")
        if image.ndim not in (2, 3):
            raise ValueError("image must have 2 or 3 dimensions")
        if image.ndim == 3 and image.shape[2] not in (1, 3, 4):
            raise ValueError("image must have 1, 3, or 4 channels")

    def detect(self, image: np.ndarray) -> List[Detection]:
        """Detect supported vehicles in one OpenCV image or video frame."""
        self._validate_image(image)
        height, width = image.shape[:2]
        blob = cv2.dnn.blobFromImage(
            image,
            1 / 255.0,
            self.input_size,
            swapRB=True,
            crop=False,
        )
        self.net.setInput(blob)
        outputs = self.net.forward(self.output_layers)

        boxes: List[List[int]] = []
        confidences: List[float] = []
        class_ids: List[int] = []
        for output in outputs:
            for detection in output:
                scores = detection[5:]
                class_id = int(np.argmax(scores))
                confidence = float(scores[class_id])
                if confidence <= self.confidence_threshold:
                    continue
                center_x, center_y, box_width, box_height = (
                    detection[0:4] * np.array([width, height, width, height])
                ).astype("int")
                x = int(center_x - box_width / 2)
                y = int(center_y - box_height / 2)
                boxes.append([x, y, int(box_width), int(box_height)])
                confidences.append(confidence)
                class_ids.append(class_id)

        if not boxes:
            return []

        kept_indices = cv2.dnn.NMSBoxes(
            boxes,
            confidences,
            self.confidence_threshold,
            self.nms_threshold,
        )
        detections: List[Detection] = []
        for index in self._flatten_indices(kept_indices):
            class_name = self.classes[class_ids[index]]
            if class_name not in SUPPORTED_VEHICLE_CLASSES:
                continue
            x, y, box_width, box_height = boxes[index]
            detections.append(
                Detection(
                    class_name=class_name,
                    confidence=confidences[index],
                    bbox=BoundingBox(x=x, y=y, width=box_width, height=box_height),
                )
            )
        return detections

    @staticmethod
    def _flatten_indices(indices: Any) -> Sequence[int]:
        if indices is None or len(indices) == 0:
            return []
        return np.asarray(indices).reshape(-1).tolist()
