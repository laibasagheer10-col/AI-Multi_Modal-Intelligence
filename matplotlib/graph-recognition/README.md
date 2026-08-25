# GraphAI: Graph Recognition and Analysis Tool

An AI-powered Graph Recognition and Analysis Tool built with Python. This application processes uploaded graphs (bar charts, line charts, scatter plots, pie charts) to detect layout components, extract labels and title using OCR, estimate data values from coordinates, and generate summaries.

---

## 🌟 Features

1. **Image Preprocessing**: Adaptive thresholding, blurring, and contour detection for precise structure parsing.
2. **Component Detection (YOLO / Heuristics)**:
   - Recognizes titles, plot areas, legends, axes, labels, and ticks.
   - Graceful fallback to OpenCV geometric heuristics if YOLO weights are not loaded.
3. **OCR Engine**: Utilizes EasyOCR to extract titles, legend text, and numerical tick values.
4. **Rule-Based Engine**: Translates geometric markers into chart classifications (e.g. adjacent bars to histogram, circles to scatter plot).
5. **Numerical Estimation**: Calibration mappings (pixel-to-coordinate ratios) to estimate coordinate points from raw pixel layout.
6. **Executive Summary Generator**: Automates trend calculations and highest/lowest values formatting.
7. **Streamlit Frontend Dashboard**: An interactive web app containing visualization overlays, raw detection inspects, and downloadable markdown/CSV reports.
8. **YOLO Dataset Export**: Built-in annotator to automatically label and save graph images for future YOLO model training.

---

## 📁 Folder Structure

```text
graph-recognition/
│
├── app.py                  # Streamlit dashboard frontend
├── preprocessing.py         # OpenCV image preprocessing operations
├── detector.py             # Ultralytics YOLOv8 detector & heuristic fallback
├── ocr_engine.py           # EasyOCR text-recognition implementation
├── rule_engine.py          # Graph type classification logic
├── value_extractor.py      # Pixel-to-axis mapping and coordinate estimation
├── summary.py              # Statistical reports & trend analysis
├── utils.py                # Visualizations overlays and directory creation
├── requirements.txt        # Package dependencies
├── generate_test_graphs.py # Matplotlib test asset generator & pipeline check
│
├── models/
│      best.pt              # YOLOv8 weight placeholder (optional)
│
├── images/                 # Generated input test images
├── outputs/                # Bounding boxes and data overlays output
├── dataset/                # Auto-generated dataset directory for training
│      images/
│      labels/
│
└── README.md               # Documentation
```

---

## 🚀 Getting Started

### 1. Installation

Ensure you have Python 3.12+ installed. Navigate to the project folder and install the dependencies:

```bash
cd graph-recognition
pip install -r requirements.txt
```

### 2. Generate Sample Graphs & Run Test Pipeline

We provide a script to automatically generate 4 sample graph images (`bar_chart.png`, `line_chart.png`, `scatter_plot.png`, `pie_chart.png`) and validate the entire analytical engine:

```bash
python generate_test_graphs.py
```

This will:
- Create sample graph images in the `images/` directory.
- Run the full preprocessing, detection, OCR, classification, and estimation pipeline.
- Save visualization results showing overlay indicators in the `outputs/` folder.

### 3. Launch the Streamlit App

Run the dashboard application locally:

```bash
streamlit run app.py
```

Open the local URL displayed (usually `http://localhost:8501`) in your browser to upload and analyze graphs.

---

## 🎯 Preparing Future YOLO Custom Training

To train a custom YOLOv8 model for graph object detection using the application's built-in annotator:

1. Launch the Streamlit app and upload a graph image.
2. The heuristic engine will generate default annotations.
3. Open the **💾 YOLO Dataset Annotator** tab.
4. Click **Save Image & YOLO Annotations**.
5. This automatically saves the resized image to `dataset/images/` and the labels to `dataset/labels/` in standardized YOLO text format:
   `<class_id> <x_center> <y_center> <width> <height>` (values normalized between 0.0 and 1.0).
6. Once you have saved a collection of images, you can train a YOLO model with `ultralytics` using:
   ```python
   from ultralytics import YOLO
   model = YOLO("yolov8n.yaml")
   model.train(data="your_dataset.yaml", epochs=100)
   ```
7. Place your resulting weights in `models/best.pt` for the detector to load them automatically on startup.
