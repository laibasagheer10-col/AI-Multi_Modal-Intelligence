import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from src.computer_vision.vehicle_monitoring.config import (
    COCO_NAMES_PATH,
    SUPPORTED_VEHICLE_CLASSES,
    YOLO_CONFIG_PATH,
    YOLO_WEIGHTS_PATH,
)
from src.computer_vision.vehicle_monitoring.detector import (
    BoundingBox,
    Detection,
    VehicleDetector,
)


class TestVehicleDetector(unittest.TestCase):
    def _detector_with_mock_model(self, outputs):
        mock_net = MagicMock()
        mock_net.getLayerNames.return_value = ["layer_1", "output"]
        mock_net.getUnconnectedOutLayers.return_value = np.array([[2]])
        mock_net.forward.return_value = outputs
        with patch("src.computer_vision.vehicle_monitoring.detector.cv2.dnn.readNetFromDarknet", return_value=mock_net, create=True):
            detector = VehicleDetector()
        return detector, mock_net

    def test_configuration_paths_and_classes(self):
        self.assertTrue(YOLO_CONFIG_PATH.name == "yolov3.cfg")
        self.assertTrue(YOLO_WEIGHTS_PATH.name == "yolov3.weights")
        self.assertTrue(COCO_NAMES_PATH.name == "coco.names")
        self.assertEqual(SUPPORTED_VEHICLE_CLASSES, {"car", "motorbike", "bus", "truck"})

    def test_initialization_loads_model_once(self):
        detector, _ = self._detector_with_mock_model([])
        self.assertIsInstance(detector, VehicleDetector)
        self.assertEqual(detector.output_layers, ["output"])

    def test_invalid_images(self):
        detector, _ = self._detector_with_mock_model([])
        with self.assertRaises(ValueError):
            detector.detect(None)
        with self.assertRaises(ValueError):
            detector.detect(np.array([]))
        with self.assertRaises(TypeError):
            detector.detect("not an image")
        with self.assertRaises(ValueError):
            detector.detect(np.zeros((10, 10, 2), dtype=np.uint8))

    def test_detection_structure_and_vehicle_filtering(self):
        car = np.zeros(85, dtype=np.float32)
        car[:5] = [0.5, 0.5, 0.4, 0.2, 1.0]
        car[5 + 2] = 0.91
        person = np.zeros(85, dtype=np.float32)
        person[:5] = [0.2, 0.2, 0.2, 0.2, 1.0]
        person[5 + 0] = 0.95
        detector, mock_net = self._detector_with_mock_model([np.array([car, person])])
        with patch("src.computer_vision.vehicle_monitoring.detector.cv2.dnn.NMSBoxes", return_value=np.array([[0]])):
            detections = detector.detect(np.zeros((100, 200, 3), dtype=np.uint8))

        self.assertEqual(len(detections), 1)
        result = detections[0]
        self.assertIsInstance(result, Detection)
        self.assertEqual(result.class_name, "car")
        self.assertIsInstance(result.bbox, BoundingBox)
        self.assertEqual(result.bbox, BoundingBox(x=60, y=40, width=80, height=20))
        self.assertGreaterEqual(result.confidence, 0.0)
        self.assertLessEqual(result.confidence, 1.0)
        self.assertEqual(set(result.to_dict()), {"class_name", "confidence", "bbox"})
        mock_net.setInput.assert_called_once()

    def test_no_detections_returns_empty_list(self):
        detector, _ = self._detector_with_mock_model([])
        self.assertEqual(detector.detect(np.zeros((20, 20, 3), dtype=np.uint8)), [])


if __name__ == "__main__":
    unittest.main()
