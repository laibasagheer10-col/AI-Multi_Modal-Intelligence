from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import cv2
import numpy as np

from src.computer_vision.vehicle_monitoring.config import SUPPORTED_VEHICLE_CLASSES
from src.computer_vision.vehicle_monitoring.detector import Detection, VehicleDetector


@dataclass(frozen=True)
class FrameResult:
    annotated_frame: np.ndarray
    detections: List[Detection]
    summary: Dict[str, int]

    @property
    def total_detections(self) -> int:
        return len(self.detections)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "detections": [detection.to_dict() for detection in self.detections],
            "summary": dict(self.summary),
            "total_detections": self.total_detections,
        }


@dataclass(frozen=True)
class VideoResult:
    output_path: str
    frames_processed: int
    detections: int
    fps: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "output_path": self.output_path,
            "frames_processed": self.frames_processed,
            "detections": self.detections,
            "fps": self.fps,
        }


class VehicleProcessor:
    """OpenCV processing layer built on the reusable VehicleDetector."""

    def __init__(self, detector: Optional[VehicleDetector] = None) -> None:
        self.detector = detector or VehicleDetector()

    def process_frame(self, frame: np.ndarray) -> FrameResult:
        """Detect and annotate one OpenCV frame."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("frame must be a non-empty NumPy image")

        detections = self.detector.detect(frame)
        annotated_frame = frame.copy()
        summary = {class_name: 0 for class_name in sorted(SUPPORTED_VEHICLE_CLASSES)}

        for detection in detections:
            summary[detection.class_name] = summary.get(detection.class_name, 0) + 1
            box = detection.bbox
            top_left = (box.x, box.y)
            bottom_right = (box.x + box.width, box.y + box.height)
            label = f"{detection.class_name} {detection.confidence:.2f}"
            cv2.rectangle(annotated_frame, top_left, bottom_right, (0, 255, 0), 2)
            cv2.putText(
                annotated_frame,
                label,
                (box.x, max(20, box.y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
            )

        return FrameResult(
            annotated_frame=annotated_frame,
            detections=detections,
            summary=summary,
        )

    def process_image(self, image: np.ndarray) -> FrameResult:
        """Process one image through the same frame pipeline."""
        return self.process_frame(image)

    def process_video(
        self,
        input_video: Union[str, Path, int],
        output_video: Union[str, Path],
        max_frames: Optional[int] = None,
    ) -> VideoResult:
        """Annotate a video frame by frame without tracking or unique counting."""
        capture = cv2.VideoCapture(input_video)
        if not capture.isOpened():
            capture.release()
            raise ValueError(f"Unable to open video input: {input_video}")

        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        source_fps = float(capture.get(cv2.CAP_PROP_FPS))
        fps = source_fps if source_fps > 0 else 30.0
        if width <= 0 or height <= 0:
            capture.release()
            raise ValueError("Video input has invalid frame dimensions")

        output_path = Path(output_video)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            capture.release()
            raise ValueError(f"Unable to open video output: {output_path}")

        frames_processed = 0
        detections_processed = 0
        try:
            while max_frames is None or frames_processed < max_frames:
                grabbed, frame = capture.read()
                if not grabbed or frame is None:
                    break
                result = self.process_frame(frame)
                writer.write(result.annotated_frame)
                frames_processed += 1
                detections_processed += result.total_detections
        finally:
            capture.release()
            writer.release()

        return VideoResult(
            output_path=str(output_path),
            frames_processed=frames_processed,
            detections=detections_processed,
            fps=fps,
        )
