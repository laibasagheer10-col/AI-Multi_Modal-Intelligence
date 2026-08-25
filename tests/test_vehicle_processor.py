import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from src.computer_vision.vehicle_monitoring.detector import BoundingBox, Detection
from src.computer_vision.vehicle_monitoring.processor import FrameResult, VehicleProcessor


class TestVehicleProcessor(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((100, 160, 3), dtype=np.uint8)
        self.detector = MagicMock()
        self.processor = VehicleProcessor(detector=self.detector)

    def test_frame_annotation_and_summary(self):
        self.detector.detect.return_value = [
            Detection("car", 0.91, BoundingBox(10, 20, 40, 30)),
            Detection("truck", 0.82, BoundingBox(70, 25, 50, 35)),
        ]

        result = self.processor.process_frame(self.frame)

        self.assertIsInstance(result, FrameResult)
        self.assertEqual(result.summary["car"], 1)
        self.assertEqual(result.summary["truck"], 1)
        self.assertEqual(result.summary["bus"], 0)
        self.assertEqual(result.summary["motorbike"], 0)
        self.assertEqual(result.total_detections, 2)
        self.assertEqual(result.annotated_frame.shape, self.frame.shape)
        self.assertFalse(np.array_equal(result.annotated_frame, self.frame))
        self.detector.detect.assert_called_once_with(self.frame)
        self.assertIn("0.91", result.to_dict()["detections"][0]["confidence"].__str__())

    def test_empty_detection_handling(self):
        self.detector.detect.return_value = []

        result = self.processor.process_image(self.frame)

        self.assertEqual(result.detections, [])
        self.assertEqual(result.total_detections, 0)
        self.assertEqual(result.summary, {"bus": 0, "car": 0, "motorbike": 0, "truck": 0})
        self.assertTrue(np.array_equal(result.annotated_frame, self.frame))

    def test_invalid_frame(self):
        with self.assertRaises(ValueError):
            self.processor.process_frame(None)
        with self.assertRaises(ValueError):
            self.processor.process_frame(np.array([]))

    def test_video_processing_uses_same_frame_processor(self):
        capture = MagicMock()
        capture.isOpened.return_value = True
        capture.get.side_effect = lambda property_id: {
            3: 160,
            4: 100,
            5: 20,
        }.get(property_id, 0)
        capture.read.side_effect = [
            (True, self.frame.copy()),
            (False, None),
        ]
        writer = MagicMock()
        self.detector.detect.return_value = [
            Detection("bus", 0.8, BoundingBox(1, 1, 10, 10)),
        ]

        with patch("src.computer_vision.vehicle_monitoring.processor.cv2.VideoCapture", return_value=capture), patch(
            "src.computer_vision.vehicle_monitoring.processor.cv2.VideoWriter", return_value=writer
        ), patch(
            "src.computer_vision.vehicle_monitoring.processor.cv2.VideoWriter_fourcc", return_value=123
        ):
            result = self.processor.process_video("input.mp4", "reports/output.mp4")

        self.assertEqual(result.frames_processed, 1)
        self.assertEqual(result.detections, 1)
        self.assertEqual(result.fps, 20.0)
        writer.write.assert_called_once()
        capture.release.assert_called_once()
        writer.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
