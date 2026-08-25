# Phase 5 & 6: Computer Vision — Vehicle Detection & Chart Analysis

## Vehicle Detection Module
- **Technology**: OpenCV `dnn` module with YOLOv3 deep neural network architecture.
- **Implementation**: `src/computer_vision/vehicle_monitoring/` (`detector.py`, `processor.py`, `config.py`).
- **Target Vehicle Classes**:
  - `car` (COCO class ID 2)
  - `motorbike` (COCO class ID 3)
  - `bus` (COCO class ID 5)
  - `truck` (COCO class ID 7)
- **Model Files & Paths**:
  - `yolov3.cfg`: Neural network architecture definition.
  - `yolov3.weights`: Pre-trained YOLO weights (Darknet format).
  - `coco.names`: 80-class COCO label mapping.
- **Input Modes Supported**:
  1. **Upload Image**: Performs single-image inference, draws bounding boxes with confidence scores, displays summary counters, and generates tabular detection logs.
  2. **Upload Video**: Frame-by-frame processing (MP4, AVI) with dynamic bounding box overlays and real-time vehicle totals.
  3. **Live Webcam**: Real-time OpenCV video stream capture and live object bounding box rendering.
- **Resilience**: The system catches missing weight file errors gracefully and displays informative instructions without crashing.

## Chart Analysis Module (Computer Vision Only)
- **Core Principle**: Chart Analysis is a dedicated computer vision and OCR pipeline. It contains **no chatbot, no RAG, no vector store, and no Ollama dependencies**.
- **Implementation**: `src/computer_vision/chart_analysis/` (`predictor.py`, `extractor.py`, `service.py`).
- **Processing Flow**:
  1. **Image Upload**: Accepts PNG, JPG, JPEG, and WEBP chart images.
  2. **Chart Classification**: MobileNetV2 deep learning classifier trained on the ChartGalaxy dataset (ImageNet pre-trained backbone, 224x224x3 input). Achieves **95.45%** accuracy across 5 distinct chart classes:
     - `horizontal_group_bar_chart_03` (Horizontal Bar Chart)
     - `vertical_bar_chart`
     - `line_chart`
     - `pie_chart`
     - `scatter_plot`
  3. **Confidence Scoring**: Evaluates prediction probability; flags charts below the threshold (e.g. 0.60) as `uncertain`.
  4. **OCR & Text Extraction**: EasyOCR combined with grayscale/CLAHE contrast enhancement to parse:
     - Title
     - X-Axis Label
     - Y-Axis Label
     - Legend / Series names
  5. **Data Extraction & Statistics**: Parses numerical values and computes:
     - Maximum (value and corresponding category)
     - Minimum (value and corresponding category)
     - Mean Average
     - Sum Total
  6. **Plot Reconstruction**: Automatically renders a reconstructed horizontal bar chart using Matplotlib for visual validation.
