from pathlib import Path
from typing import FrozenSet

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = PROJECT_ROOT / "FA23-BCS-481(vehicle_monitoring_project)" / "vehicle_monitoring_project" / "models"
YOLO_CONFIG_PATH = MODEL_DIR / "yolov3.cfg"
YOLO_WEIGHTS_PATH = MODEL_DIR / "yolov3.weights"
COCO_NAMES_PATH = MODEL_DIR / "coco.names"

CONFIDENCE_THRESHOLD = 0.4
NMS_THRESHOLD = 0.4
INPUT_SIZE = (416, 416)
SUPPORTED_VEHICLE_CLASSES: FrozenSet[str] = frozenset({
    "car",
    "motorbike",
    "bus",
    "truck",
})
