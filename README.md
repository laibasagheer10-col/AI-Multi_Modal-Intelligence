# AI-Powered Multi-Modal Intelligence and Analysis Platform

This repository contains six related data, machine-learning, and computer-vision phases:

1. Reddit lead collection and preprocessing
2. Exploratory data analysis
3. Classical machine learning
4. TensorFlow deep learning
5. Vehicle detection with YOLOv3 and OpenCV
6. Chart classification, OCR extraction, and local Ollama question answering

The main user-facing application is the unified Streamlit intelligence dashboard located at `app.py`.

## Project Layout

```text
final_task/
|-- app.py                           Unified Streamlit Dashboard (Primary Console)
|-- data/
|   |-- raw/                         Reddit scraper exports
|   |-- processed/                   Cleaned Reddit data
|   `-- chart_galaxy/                Chart image dataset and metadata
|-- models/
|   |-- chart_classifier/            Keras chart classifier
|   |-- deep_learning/               Saved ANN & CNN Keras models
|   `-- trained/                     Classical ML model artifacts
|-- reports/
|   |-- chart_analysis/              Chart predictions and extraction reports
|   |-- deep_learning/               ANN/CNN loss curves & comparison CSVs
|   |-- eda/                         EDA tables, figures, and insights
|   `-- ml/                          ML evaluation reports
|-- scripts/                         Runnable pipeline and utility scripts
|-- src/
|   |-- data_collection/             Playwright Reddit scraper
|   |-- preprocessing/               Cleaning and validation
|   |-- data_loader/                 Reusable dataset loader
|   |-- eda/                         Statistical analysis and plots
|   |-- ml/                          Classical ML training and evaluation
|   |-- deep_learning/               ANN and CNN implementations
|   `-- computer_vision/
|       |-- vehicle_monitoring/      Reusable YOLOv3 detector
|       `-- chart_analysis/          Chart analysis services & predictor
|-- tests/                           Unit and integration test suite
|-- requirements.txt                 Python dependencies
`-- README.md
```

## Requirements and Installation

- Python 3.10 or newer is recommended (tested on Python 3.12).
- Windows users should run the commands below from PowerShell.
- TensorFlow, PyTorch, EasyOCR, and OpenCV can require substantial disk space and compatible native/runtime support.
- Internet access is needed for Reddit, Hugging Face dataset preparation, and initial dataset loads.

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m playwright install chromium
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`.

## Run the Unified Dashboard

Launch the unified multi-modal dashboard from the project root:

```powershell
python -m streamlit run app.py
```

Open the URL printed by Streamlit, normally `http://localhost:8501`.

### Unified Dashboard Pages

1. **🏠 Overview**: Executive dashboard summary, platform architecture, and model metrics.
2. **📥 Reddit & EDA**: Dynamic Reddit lead scraping by keyword (e.g. `Flutter developer`, `Python developer`), field cleaning, duplicate removal, and distribution plots.
3. **🤖 Machine Learning**: Performance metrics, cross-validation scores, and comparison charts for scikit-learn models (SVC, Random Forest, etc.) on Breast Cancer and Diabetes datasets.
4. **🧠 ANN**: Tabular binary diagnostics on Breast Cancer dataset, interactive Keras ANN training, optimizer comparison (`adam`, `sgd`, `rmsprop`), and loss/accuracy curves.
5. **🔢 CNN**: MNIST handwritten digit sample preview, Model A vs Model B accuracy/loss comparison, data augmentation impact, and interactive digit prediction.
6. **🚗 Vehicle Detection**: Real-time vehicle counting and classification (`car`, `motorbike`, `bus`, `truck`) using OpenCV YOLOv3 on uploaded images, video files, or webcam.
7. **📊 Chart Analysis**: MobileNetV2 layout classification, EasyOCR text parsing, category-value data extraction, and horizontal bar chart plot reconstruction.
8. **💬 Chart Q&A**: Interactive chat assistant grounded in OCR chart context using local Ollama LLM.

### Model Requirements & External Services

- **Vehicle Detection (YOLOv3)**: Requires the following weight files:
  - `FA23-BCS-481(vehicle_monitoring_project)/vehicle_monitoring_project/models/yolov3.cfg`
  - `FA23-BCS-481(vehicle_monitoring_project)/vehicle_monitoring_project/models/yolov3.weights`
  - `FA23-BCS-481(vehicle_monitoring_project)/vehicle_monitoring_project/models/coco.names`
  *If weights are missing, the UI gracefully displays an alert instead of crashing.*

- **Chart Classifier**: Requires the checked-in Keras model artifact:
  - `models/chart_classifier/chart_classifier.keras`

- **Ollama AI Assistant (Optional)**: Required for conversational Q&A on charts. Start Ollama separately and ensure `llama3.2:latest` is installed:

```powershell
ollama serve
ollama pull llama3.2:latest
```

The endpoint is configured at `http://localhost:11434/api/generate`. If Ollama is offline or unavailable, the dashboard handles it gracefully by displaying classification/extraction results alongside a clear offline status message.

## Run the Pipelines

Run commands from the repository root. Scripts add the repository root to `sys.path`, so no package installation of this project is required.

### Phase 1: Reddit Collection and Cleaning

```powershell
python scripts/run_data_pipeline.py
```

The scraper uses Playwright and the defaults in `src/data_collection/config.py`. It collects configured Reddit URLs, extracts lead fields, removes duplicates, validates records, and writes:

- `data/raw/reddit_posts.csv`
- `data/raw/reddit_posts.json`
- `data/processed/reddit_clean.csv`

The default scraper opens a visible browser and uses the `browser_profile/` directory for browser state.

### Phase 2: Exploratory Data Analysis

```powershell
python scripts/run_eda.py
```

This reads the processed Reddit CSV and creates summary tables, missing-value and duplicate reports, categorical/numeric analysis, outlier analysis, correlations, figures, and `reports/eda/insights.txt`.

### Phase 3: Classical Machine Learning

```powershell
python scripts/run_ml_trainer.py
```

The trainer evaluates registered scikit-learn classification and regression models, cross-validation, tuning, and ensemble workflows. Reports are written to `reports/ml/`; serialized artifacts are written to `models/trained/`. The runner uses built-in scikit-learn datasets rather than the Reddit dataset.

### Phase 4: Deep Learning

```powershell
python scripts/run_deep_learning.py
```

This phase contains TensorFlow/Keras workflows for tabular ANN classification on the Breast Cancer dataset and CNN experiments on MNIST, including optimizer/augmentation comparisons and saved reports under `reports/deep_learning/`.

### Phase 5: Vehicle Monitoring

The reusable API is documented in `src/computer_vision/vehicle_monitoring/README.md`. It processes OpenCV images or videos and returns frame-level detections for `car`, `motorbike`, `bus`, and `truck`.

Required model files are resolved by the vehicle-monitoring configuration:

```text
models/yolov3.cfg
models/yolov3.weights
models/coco.names
```

Example:

```python
import cv2
from src.computer_vision.vehicle_monitoring import VehicleProcessor

image = cv2.imread("input.jpg")
result = VehicleProcessor().process_image(image)
cv2.imwrite("annotated.jpg", result.annotated_frame)
print(result.to_dict())
```

Detection totals are per frame. The reusable detector does not track identities, so video totals do not represent unique vehicles. The nested legacy dashboard also contains optional license-plate OCR and email-alert code; those features are separate from the reusable detector.

### Phase 6: Chart Analysis Utilities

Prepare the ChartGalaxy preview dataset:

```powershell
python scripts/prepare_chart_galaxy.py
python scripts/audit_chart_galaxy.py
```

Train or rebuild the chart classifier:

```powershell
python scripts/train_chart_classifier.py
```

Run prediction for one image:

```powershell
python scripts/predict_chart.py path\to\chart.png --threshold 0.60 --output reports/chart_analysis/prediction.json
```

Generate optional examples and reports:

```powershell
python scripts/generate_inference_examples.py
python scripts/generate_chart_extraction_report.py
python scripts/generate_ollama_examples.py
```

The classifier uses five fixed classes. The extractor combines EasyOCR with grayscale/CLAHE preprocessing and layout heuristics. Numeric extraction is currently implemented for `horizontal_group_bar_chart_03`; other supported chart classes may return labels or metadata without numeric values.

## Configuration

There is currently no environment-variable configuration for the primary pipelines. Important settings are code-defined:

- Reddit URLs, search terms, location, result limit, and browser visibility: `src/data_collection/config.py`
- Chart model path and confidence threshold: `src/computer_vision/chart_analysis/predictor.py` and `app.py`
- Ollama URL and model: `src/computer_vision/chart_analysis/service.py`
- Vehicle model paths and detection thresholds: `src/computer_vision/vehicle_monitoring/config.py`

Do not commit credentials. The legacy vehicle dashboard looks for `smtp_config.json` or SMTP environment variables when email alerts are enabled; keep those values local.

## Tests

Run the complete suite:

```powershell
python -m pytest tests/ -q
```

Run focused suites:

```powershell
python -m pytest tests/test_chart_analysis.py -q
python -m pytest tests/test_vehicle_detector.py -q
python -m pytest tests/test_vehicle_processor.py -q
python -m pytest tests/test_pipeline.py -q
python -m pytest tests/test_ml_trainer.py -q
python -m pytest tests/test_deep_learning.py -q
```

Some tests inspect real model/data artifacts or download/cache MNIST, so the complete suite may need the dependencies, checked-in artifacts, and network access described above.

## Chart Extraction Warnings

The extractor exposes warnings when OCR/layout results need caution, including:

- category and numeric-value count mismatches
- possible legend or geographic metadata leaking into categories
- low-confidence OCR text

When counts do not match, the implementation truncates pairing to the shorter sequence. Treat extracted values as estimates, especially for charts outside the training distribution.

## Known Limitations

- The chart classifier is a small proof-of-concept model, not a general chart recognizer.
- OCR and geometric extraction are sensitive to image quality, fonts, rotation, and chart layout.
- Ollama answers are grounded in extracted data, but extraction itself can be incomplete or incorrect.
- Vehicle detection is frame-based and does not provide unique-vehicle tracking.
- Reddit scraping depends on external site availability and browser behavior.
- Generated files under `data/`, `reports/`, and model-output directories may change after pipeline runs.

## Development Notes

Keep generated datasets, reports, temporary uploads, and model outputs out of source-control changes unless they are intentional artifacts. When adding a new workflow, document its entry point, required assets, input format, output paths, and a focused test in this README.
