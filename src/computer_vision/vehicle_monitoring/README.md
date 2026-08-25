# Vehicle Monitoring

Reusable YOLOv3/OpenCV vehicle detection for the capstone Computer Vision module.

## Purpose

This module detects supported vehicle classes in OpenCV images and video frames, draws bounding boxes with confidence scores, and returns structured detection summaries. It has no dependency on Streamlit, EasyOCR, SMTP, or license-plate processing.

## Supported Classes

The detector uses the existing COCO labels and filters:

- `car`
- `motorbike`
- `bus`
- `truck`

## Model Assets

The module uses one authoritative YOLOv3 asset set from the existing project:

- `models/yolov3.cfg`
- `models/yolov3.weights`
- `models/coco.names`

Paths are resolved by `config.py`; absolute machine-specific paths are not required.

## Image Processing

```python
import cv2
from src.computer_vision.vehicle_monitoring import VehicleProcessor

image = cv2.imread("input.jpg")
processor = VehicleProcessor()
result = processor.process_image(image)

cv2.imwrite("annotated.jpg", result.annotated_frame)
print(result.summary)
print(result.total_detections)
```

`result.detections` contains `Detection` objects with this structure:

```python
{
    "class_name": "car",
    "confidence": 0.91,
    "bbox": {
        "x": 100,
        "y": 80,
        "width": 200,
        "height": 120
    }
}
```

Use `detection.to_dict()` to serialize an individual detection.

## Video Processing

```python
from src.computer_vision.vehicle_monitoring import VehicleProcessor

processor = VehicleProcessor()
result = processor.process_video(
    input_video="input.mp4",
    output_video="annotated.mp4",
)

print(result.to_dict())
```

A webcam can be used as an OpenCV input source with `input_video=0`:

```python
result = processor.process_video(0, "webcam_recording.mp4")
```

## Detection Counts

`FrameResult.summary` reports detections for the current frame, for example:

```python
{"bus": 0, "car": 2, "motorbike": 1, "truck": 0}
```

**Frame-level detection counts do not represent unique vehicles across a video.** The module intentionally does not implement tracking or unique vehicle counting.

## Core Dependencies

The reusable module requires:

- `opencv-python`
- `numpy`

The original Streamlit dashboard and optional license-plate/OCR features have additional dependencies, but they are not imported by this module.
