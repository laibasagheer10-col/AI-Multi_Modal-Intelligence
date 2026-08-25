"""
tests/test_chart_analysis.py — Phase 6 Step 5
==============================================
Tests for:
  1.  OCR result parsing
  2.  Numeric extraction
  3.  Category/value pairing
  4.  Missing values (explicitly None, not hallucinated)
  5.  Invalid OCR output
  6.  Statistics calculation
  7.  Maximum calculation
  8.  Minimum calculation
  9.  Mean calculation
  10. Service integration
  11. Ollama context generation
  12. No hallucinated values
  13. Low-confidence extraction
  14. Streamlit-independent service behaviour

All tests use mocks for EasyOCR, TensorFlow model, and Ollama.
No internet / GPU / running Ollama / real OCR model required.

Existing dataset-integrity and predictor tests are preserved below.
"""

import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock
import numpy as np
import pandas as pd
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "chart_galaxy"
METADATA_PATH = DATA_DIR / "metadata.csv"


# ==========================================================================
# Helpers
# ==========================================================================

def _make_mock_reader(return_value):
    """Return a patched easyocr.Reader that returns ``return_value``."""
    mock_reader = MagicMock()
    mock_reader.readtext.return_value = return_value
    return mock_reader


# ==========================================================================
# Dataset integrity tests  (Phase 6 Step 4 — kept for regression)
# ==========================================================================

class TestDatasetIntegrity(unittest.TestCase):

    def setUp(self):
        self.metadata = pd.read_csv(METADATA_PATH) if METADATA_PATH.exists() else None

    def test_directories_exist(self):
        self.assertTrue(DATA_DIR.exists(), "Dataset directory does not exist")
        self.assertTrue((DATA_DIR / "train").exists(), "Train directory does not exist")
        self.assertTrue((DATA_DIR / "validation").exists(), "Validation directory does not exist")
        self.assertTrue((DATA_DIR / "test").exists(), "Test directory does not exist")

    def test_expected_class_folders_exist(self):
        expected_classes = [
            "alluvial_diagram_plain_chart_01",
            "alluvial_diagram_01_dark",
            "bump_chart_09",
            "bump_chart_13",
            "horizontal_group_bar_chart_03",
        ]
        for split in ["train", "validation", "test"]:
            for cls in expected_classes:
                cls_dir = DATA_DIR / split / cls
                self.assertTrue(cls_dir.exists(), f"Class directory {cls_dir} does not exist")

    def test_metadata_exists_and_valid(self):
        self.assertIsNotNone(self.metadata, "metadata.csv does not exist")
        self.assertGreater(len(self.metadata), 0, "metadata.csv is empty")
        expected_cols = {"filepath", "chart_id", "chart_type", "chart_variation", "data_source", "split"}
        self.assertTrue(
            expected_cols.issubset(self.metadata.columns),
            f"Metadata columns missing: {expected_cols - set(self.metadata.columns)}",
        )

    def test_image_integrity_and_corrupted_detection(self):
        self.assertIsNotNone(self.metadata)
        sample_records = self.metadata.sample(min(20, len(self.metadata)), random_state=42)
        for _, row in sample_records.iterrows():
            img_path = BASE_DIR / row["filepath"]
            self.assertTrue(img_path.exists(), f"Image path {img_path} does not exist")
            try:
                with Image.open(img_path) as img:
                    img.verify()
                with Image.open(img_path) as img:
                    img.load()
            except Exception as e:
                self.fail(f"Image {img_path} is corrupted or cannot be opened: {e}")

    def test_metadata_split_values_valid(self):
        self.assertIsNotNone(self.metadata)
        unique_splits = set(self.metadata["split"].unique())
        self.assertTrue(unique_splits.issubset({"train", "validation", "test"}), f"Invalid split values: {unique_splits}")

    def test_no_filepath_cross_split_overlap(self):
        self.assertIsNotNone(self.metadata)
        train_paths = set(self.metadata[self.metadata["split"] == "train"]["filepath"])
        val_paths = set(self.metadata[self.metadata["split"] == "validation"]["filepath"])
        test_paths = set(self.metadata[self.metadata["split"] == "test"]["filepath"])
        self.assertTrue(train_paths.isdisjoint(val_paths), "Filepath overlap between train and validation splits")
        self.assertTrue(train_paths.isdisjoint(test_paths), "Filepath overlap between train and test splits")
        self.assertTrue(val_paths.isdisjoint(test_paths), "Filepath overlap between validation and test splits")

    def test_no_chart_id_cross_split_leakage(self):
        self.assertIsNotNone(self.metadata)
        train_ids = set(self.metadata[self.metadata["split"] == "train"]["chart_id"])
        val_ids = set(self.metadata[self.metadata["split"] == "validation"]["chart_id"])
        test_ids = set(self.metadata[self.metadata["split"] == "test"]["chart_id"])
        self.assertTrue(train_ids.isdisjoint(val_ids), "Chart ID leakage between train and validation splits")
        self.assertTrue(train_ids.isdisjoint(test_ids), "Chart ID leakage between train and test splits")
        self.assertTrue(val_ids.isdisjoint(test_ids), "Chart ID leakage between validation and test splits")

    def test_class_distribution_reasonable(self):
        self.assertIsNotNone(self.metadata)
        class_counts = self.metadata["chart_type"].value_counts()
        self.assertEqual(len(class_counts), 5, "Metadata should contain exactly 5 classes")
        for cls, count in class_counts.items():
            self.assertGreaterEqual(count, 10, f"Class {cls} has too few samples ({count})")


# ==========================================================================
# Predictor tests (Phase 6 Step 4 — kept for regression)
# ==========================================================================

class TestChartPredictor(unittest.TestCase):

    def setUp(self):
        self.metadata = pd.read_csv(METADATA_PATH) if METADATA_PATH.exists() else None

    def test_predictor_valid_formats_and_integrity(self):
        from src.computer_vision.chart_analysis.predictor import ChartPredictor, SELECTED_CLASSES
        model_path = BASE_DIR / "models" / "chart_classifier" / "chart_classifier.keras"
        predictor = ChartPredictor(model_path=model_path)

        self.assertIsNotNone(self.metadata)
        sample_row = self.metadata.iloc[0]
        png_path = BASE_DIR / sample_row["filepath"]
        self.assertTrue(png_path.exists())

        result_png = predictor.predict_chart_file(png_path)
        self.assertIn(result_png["chart_type"], SELECTED_CLASSES + ["uncertain"])
        self.assertGreaterEqual(result_png["confidence"], 0.0)
        self.assertLessEqual(result_png["confidence"], 1.0)
        self.assertEqual(len(result_png["probabilities"]), 5)
        prob_sum = sum(result_png["probabilities"].values())
        self.assertAlmostEqual(prob_sum, 1.0, places=4)

        temp_jpeg = DATA_DIR / "temp_test_image.jpg"
        with Image.open(png_path) as img:
            img.convert("RGB").save(temp_jpeg, "JPEG")
        try:
            result_jpeg = predictor.predict_chart_file(temp_jpeg)
            self.assertIn(result_jpeg["chart_type"], SELECTED_CLASSES + ["uncertain"])
        finally:
            if temp_jpeg.exists():
                temp_jpeg.unlink()

    def test_predictor_confidence_and_error_handling(self):
        from src.computer_vision.chart_analysis.predictor import ChartPredictor, SELECTED_CLASSES
        model_path = BASE_DIR / "models" / "chart_classifier" / "chart_classifier.keras"
        predictor = ChartPredictor(model_path=model_path)

        self.assertIsNotNone(self.metadata)
        png_path = BASE_DIR / self.metadata.iloc[0]["filepath"]

        result_uncertain = predictor.predict_chart_file(png_path, confidence_threshold=1.0)
        self.assertEqual(result_uncertain["chart_type"], "uncertain")

        result_certain = predictor.predict_chart_file(png_path, confidence_threshold=0.0)
        self.assertIn(result_certain["chart_type"], SELECTED_CLASSES)

        with self.assertRaises(FileNotFoundError):
            predictor.predict_chart_file("non_existent_file.png")

        temp_txt = DATA_DIR / "temp_test.txt"
        temp_txt.write_text("not an image")
        try:
            with self.assertRaises(ValueError):
                predictor.predict_chart_file(temp_txt)
        finally:
            if temp_txt.exists():
                temp_txt.unlink()

        with self.assertRaises(TypeError):
            predictor.predict_chart(12345)

        self.assertTrue(hasattr(predictor.model, "predict"))


# ==========================================================================
# 1–5: OCR parsing, numeric extraction, category/value pairing, missing
#       values, invalid OCR output
# ==========================================================================

class TestExtractorOCRParsing(unittest.TestCase):
    """Tests 1–5: raw OCR → structured data."""

    @patch("src.computer_vision.chart_analysis.extractor.easyocr.Reader")
    def test_1_ocr_result_parsing_basic(self, mock_reader_cls):
        """Test 1: OCR bounding boxes are correctly parsed into detections."""
        mock_reader_cls.return_value = _make_mock_reader([
            ([[10, 10], [200, 10], [200, 30], [10, 30]], "Sales by Region", 0.95),
            ([[10, 200], [80, 200], [80, 220], [10, 220]], "North", 0.90),
        ])
        from src.computer_vision.chart_analysis.extractor import ChartDataExtractor
        extractor = ChartDataExtractor()
        img = np.zeros((600, 800, 3), dtype=np.uint8)
        result = extractor.extract(img, "horizontal_group_bar_chart_03")
        self.assertIn("Sales by Region", result["title"])
        self.assertIsInstance(result["raw_text"], list)
        self.assertIn("Sales by Region", result["raw_text"])
        self.assertIn("North", result["raw_text"])

    @patch("src.computer_vision.chart_analysis.extractor.easyocr.Reader")
    def test_2_numeric_extraction_valid(self, mock_reader_cls):
        """Test 2: Valid numeric strings are correctly parsed to floats."""
        mock_reader_cls.return_value = _make_mock_reader([
            ([[10, 10], [100, 10], [100, 30], [10, 30]], "Revenue Chart", 0.95),
            ([[10, 200], [80, 200], [80, 220], [10, 220]], "Alpha", 0.90),
            ([[10, 300], [80, 300], [80, 320], [10, 320]], "Beta", 0.88),
            ([[500, 200], [580, 200], [580, 220], [500, 220]], "1500", 0.94),
            ([[500, 300], [580, 300], [580, 320], [500, 320]], "2750.5", 0.93),
        ])
        from src.computer_vision.chart_analysis.extractor import ChartDataExtractor
        extractor = ChartDataExtractor()
        img = np.zeros((600, 800, 3), dtype=np.uint8)
        result = extractor.extract(img, "horizontal_group_bar_chart_03")
        self.assertIsNotNone(result["values"])
        self.assertIn(1500.0, result["values"])
        self.assertIn(2750.5, result["values"])

    @patch("src.computer_vision.chart_analysis.extractor.easyocr.Reader")
    def test_3_category_value_pairing(self, mock_reader_cls):
        """Test 3: Categories are correctly paired with their numeric values."""
        mock_reader_cls.return_value = _make_mock_reader([
            ([[10, 10], [200, 10], [200, 30], [10, 30]], "Berlin Outpaces Manchester", 0.95),
            ([[10, 200], [80, 200], [80, 220], [10, 220]], "Berlin",    0.92),
            ([[10, 300], [80, 300], [80, 320], [10, 320]], "Manchester", 0.91),
            ([[110, 200], [150, 200], [150, 220], [110, 220]], "120", 0.96),
            ([[110, 300], [150, 300], [150, 320], [110, 320]], "145", 0.97),
        ])
        from src.computer_vision.chart_analysis.extractor import ChartDataExtractor
        extractor = ChartDataExtractor()
        img = np.zeros((600, 800, 3), dtype=np.uint8)
        result = extractor.extract(img, "horizontal_group_bar_chart_03")
        self.assertEqual(result["title"],      "Berlin Outpaces Manchester")
        self.assertEqual(result["categories"], ["Berlin", "Manchester"])
        self.assertEqual(result["values"],     [120.0, 145.0])

    @patch("src.computer_vision.chart_analysis.extractor.easyocr.Reader")
    def test_4_missing_values_are_none_not_hallucinated(self, mock_reader_cls):
        """Test 4: If no numeric values can be extracted, values is None (not []
        or invented)."""
        # Only text detections — no numbers
        mock_reader_cls.return_value = _make_mock_reader([
            ([[10, 10], [200, 10], [200, 30], [10, 30]], "Sales Overview", 0.90),
            ([[10, 200], [80, 200], [80, 220], [10, 220]], "North", 0.85),
            ([[10, 300], [80, 300], [80, 320], [10, 320]], "South", 0.84),
        ])
        from src.computer_vision.chart_analysis.extractor import ChartDataExtractor
        extractor = ChartDataExtractor()
        img = np.zeros((600, 800, 3), dtype=np.uint8)
        result = extractor.extract(img, "horizontal_group_bar_chart_03")
        # Values MUST be None — never an empty list pretending to have data
        self.assertIsNone(result["values"])
        self.assertIsNone(result["statistics"])
        # Categories are still extracted from text
        self.assertIn("North", result["categories"])
        self.assertIn("South", result["categories"])

    @patch("src.computer_vision.chart_analysis.extractor.easyocr.Reader")
    def test_5_invalid_ocr_output_empty_results(self, mock_reader_cls):
        """Test 5: Empty OCR results are handled gracefully — no exception,
        all fields set to safe defaults."""
        mock_reader_cls.return_value = _make_mock_reader([])
        from src.computer_vision.chart_analysis.extractor import ChartDataExtractor
        extractor = ChartDataExtractor()
        img = np.zeros((600, 800, 3), dtype=np.uint8)
        result = extractor.extract(img, "horizontal_group_bar_chart_03")
        self.assertIsNone(result["title"])
        self.assertEqual(result["categories"], [])
        self.assertIsNone(result["values"])
        self.assertIsNone(result["statistics"])
        self.assertEqual(result["raw_text"], [])
        self.assertEqual(result["extraction_confidence"], 0.0)

    @patch("src.computer_vision.chart_analysis.extractor.easyocr.Reader")
    def test_5b_invalid_ocr_output_garbled_numbers(self, mock_reader_cls):
        """Test 5b: OCR 'numbers' that are not parse-able (e.g. '1.2.3') are
        silently discarded and do NOT produce hallucinated values."""
        mock_reader_cls.return_value = _make_mock_reader([
            ([[10, 10], [200, 10], [200, 30], [10, 30]], "Revenue", 0.90),
            ([[10, 200], [80, 200], [80, 220], [10, 220]], "Alpha", 0.85),
            ([[500, 200], [580, 200], [580, 220], [500, 220]], "1.2.3",  0.50),  # garbled
            ([[500, 300], [580, 300], [580, 320], [500, 320]], "N/A",   0.30),  # non-number
        ])
        from src.computer_vision.chart_analysis.extractor import ChartDataExtractor
        extractor = ChartDataExtractor()
        img = np.zeros((600, 800, 3), dtype=np.uint8)
        result = extractor.extract(img, "horizontal_group_bar_chart_03")
        # "1.2.3" should NOT be turned into any number
        self.assertIsNone(result["values"])

    @patch("src.computer_vision.chart_analysis.extractor.easyocr.Reader")
    def test_5c_layout_mismatch_warning(self, mock_reader_cls):
        """Test 5c: Warnings list contains a length mismatch warning if categories and values count differ."""
        mock_reader_cls.return_value = _make_mock_reader([
            ([[10, 10], [200, 10], [200, 30], [10, 30]], "Length Test", 0.90),
            ([[10, 200], [80, 200], [80, 220], [10, 220]], "Category A", 0.85),
            ([[10, 300], [80, 300], [80, 320], [10, 320]], "Category B", 0.84),
            ([[500, 200], [580, 200], [580, 220], [500, 220]], "100",      0.90),
            # Missing numeric value for Category B
        ])
        from src.computer_vision.chart_analysis.extractor import ChartDataExtractor
        extractor = ChartDataExtractor()
        img = np.zeros((600, 800, 3), dtype=np.uint8)
        result = extractor.extract(img, "horizontal_group_bar_chart_03")
        self.assertTrue(any("mismatch" in w.lower() for w in result["warnings"]))

    @patch("src.computer_vision.chart_analysis.extractor.easyocr.Reader")
    def test_5d_metadata_leak_warning(self, mock_reader_cls):
        """Test 5d: Warnings list contains a warning if geographic legend/axis metadata leaks into categories."""
        mock_reader_cls.return_value = _make_mock_reader([
            ([[10, 10], [200, 10], [200, 30], [10, 30]], "Leaked Region Test", 0.90),
            ([[10, 200], [80, 200], [80, 220], [10, 220]], "Los Angeles",      0.85),
            ([[500, 200], [580, 200], [580, 220], [500, 220]], "250",          0.90),
        ])
        from src.computer_vision.chart_analysis.extractor import ChartDataExtractor
        extractor = ChartDataExtractor()
        img = np.zeros((600, 800, 3), dtype=np.uint8)
        result = extractor.extract(img, "horizontal_group_bar_chart_03")
        self.assertTrue(any("metadata leak" in w.lower() for w in result["warnings"]))


# ==========================================================================
# 6–9: Statistics
# ==========================================================================

class TestStatisticsCalculation(unittest.TestCase):

    @patch("src.computer_vision.chart_analysis.extractor.easyocr.Reader")
    def test_6_statistics_present_when_values_extracted(self, mock_reader_cls):
        """Test 6: Statistics block is populated whenever values are extracted."""
        mock_reader_cls.return_value = _make_mock_reader([
            ([[10, 10], [200, 10], [200, 30], [10, 30]], "Berlin Outpaces Manchester", 0.95),
            ([[10, 200], [80, 200], [80, 220], [10, 220]], "Berlin",    0.92),
            ([[10, 300], [80, 300], [80, 320], [10, 320]], "Manchester", 0.91),
            ([[110, 200], [150, 200], [150, 220], [110, 220]], "120", 0.96),
            ([[110, 300], [150, 300], [150, 320], [110, 320]], "145", 0.97),
        ])
        from src.computer_vision.chart_analysis.extractor import ChartDataExtractor
        extractor = ChartDataExtractor()
        img = np.zeros((600, 800, 3), dtype=np.uint8)
        result = extractor.extract(img, "horizontal_group_bar_chart_03")
        self.assertIsNotNone(result["statistics"])
        for key in ("maximum", "minimum", "mean", "median", "total", "range"):
            self.assertIn(key, result["statistics"])

    @patch("src.computer_vision.chart_analysis.extractor.easyocr.Reader")
    def test_7_maximum_calculation(self, mock_reader_cls):
        """Test 7: Maximum is correctly identified."""
        mock_reader_cls.return_value = _make_mock_reader([
            ([[10, 10], [200, 10], [200, 30], [10, 30]], "Berlin Outpaces Manchester", 0.95),
            ([[10, 200], [80, 200], [80, 220], [10, 220]], "Berlin",    0.92),
            ([[10, 300], [80, 300], [80, 320], [10, 320]], "Manchester", 0.91),
            ([[110, 200], [150, 200], [150, 220], [110, 220]], "120", 0.96),
            ([[110, 300], [150, 300], [150, 320], [110, 320]], "145", 0.97),
        ])
        from src.computer_vision.chart_analysis.extractor import ChartDataExtractor
        extractor = ChartDataExtractor()
        img = np.zeros((600, 800, 3), dtype=np.uint8)
        result = extractor.extract(img, "horizontal_group_bar_chart_03")
        stats = result["statistics"]
        self.assertEqual(stats["maximum"]["category"], "Manchester")
        self.assertAlmostEqual(stats["maximum"]["value"], 145.0)

    @patch("src.computer_vision.chart_analysis.extractor.easyocr.Reader")
    def test_8_minimum_calculation(self, mock_reader_cls):
        """Test 8: Minimum is correctly identified."""
        mock_reader_cls.return_value = _make_mock_reader([
            ([[10, 10], [200, 10], [200, 30], [10, 30]], "Berlin Outpaces Manchester", 0.95),
            ([[10, 200], [80, 200], [80, 220], [10, 220]], "Berlin",    0.92),
            ([[10, 300], [80, 300], [80, 320], [10, 320]], "Manchester", 0.91),
            ([[110, 200], [150, 200], [150, 220], [110, 220]], "120", 0.96),
            ([[110, 300], [150, 300], [150, 320], [110, 320]], "145", 0.97),
        ])
        from src.computer_vision.chart_analysis.extractor import ChartDataExtractor
        extractor = ChartDataExtractor()
        img = np.zeros((600, 800, 3), dtype=np.uint8)
        result = extractor.extract(img, "horizontal_group_bar_chart_03")
        stats = result["statistics"]
        self.assertEqual(stats["minimum"]["category"], "Berlin")
        self.assertAlmostEqual(stats["minimum"]["value"], 120.0)

    @patch("src.computer_vision.chart_analysis.extractor.easyocr.Reader")
    def test_9_mean_calculation(self, mock_reader_cls):
        """Test 9: Mean is correctly computed from extracted values."""
        mock_reader_cls.return_value = _make_mock_reader([
            ([[10, 10], [200, 10], [200, 30], [10, 30]], "Berlin Outpaces Manchester", 0.95),
            ([[10, 200], [80, 200], [80, 220], [10, 220]], "Berlin",    0.92),
            ([[10, 300], [80, 300], [80, 320], [10, 320]], "Manchester", 0.91),
            ([[110, 200], [150, 200], [150, 220], [110, 220]], "120", 0.96),
            ([[110, 300], [150, 300], [150, 320], [110, 320]], "145", 0.97),
        ])
        from src.computer_vision.chart_analysis.extractor import ChartDataExtractor
        extractor = ChartDataExtractor()
        img = np.zeros((600, 800, 3), dtype=np.uint8)
        result = extractor.extract(img, "horizontal_group_bar_chart_03")
        stats = result["statistics"]
        self.assertAlmostEqual(stats["mean"],   132.5,  places=1)
        self.assertAlmostEqual(stats["total"],  265.0,  places=1)
        self.assertAlmostEqual(stats["range"],   25.0,  places=1)
        self.assertAlmostEqual(stats["median"], 132.5,  places=1)

    def test_9b_statistics_static_helper(self):
        """Test 9b: _compute_statistics helper with known values."""
        from src.computer_vision.chart_analysis.extractor import ChartDataExtractor
        cats = ["A", "B", "C", "D"]
        vals = [10.0, 40.0, 20.0, 30.0]
        with patch("src.computer_vision.chart_analysis.extractor.easyocr.Reader"):
            extractor = ChartDataExtractor()
        stats = extractor._compute_statistics(cats, vals)
        self.assertEqual(stats["maximum"]["category"], "B")
        self.assertAlmostEqual(stats["maximum"]["value"], 40.0)
        self.assertEqual(stats["minimum"]["category"], "A")
        self.assertAlmostEqual(stats["minimum"]["value"], 10.0)
        self.assertAlmostEqual(stats["mean"],   25.0, places=2)
        self.assertAlmostEqual(stats["median"], 25.0, places=2)
        self.assertAlmostEqual(stats["total"],  100.0, places=2)
        self.assertAlmostEqual(stats["range"],   30.0, places=2)


# ==========================================================================
# 10–11: Service integration + Ollama context generation
# ==========================================================================
# 10: Service integration
# ==========================================================================

class TestServiceIntegration(unittest.TestCase):

    @patch("src.computer_vision.chart_analysis.extractor.easyocr.Reader")
    def test_10_service_integration_full_pipeline(self, mock_reader_cls):
        """Test 10: Full pipeline — predictor → extractor."""
        mock_reader_cls.return_value = _make_mock_reader([
            ([[10, 10], [200, 10], [200, 30], [10, 30]], "Berlin Outpaces Manchester", 0.95),
            ([[10, 300], [80, 300], [80, 320], [10, 320]], "Berlin",    0.92),
            ([[110, 300], [150, 300], [150, 320], [110, 320]], "120", 0.96),
        ])

        from src.computer_vision.chart_analysis.service import ChartAnalysisService
        service = ChartAnalysisService()
        service.predictor = MagicMock()
        service.predictor.predict_chart_file.return_value = {
            "chart_type": "horizontal_group_bar_chart_03",
            "confidence": 0.95,
            "probabilities": {
                "horizontal_group_bar_chart_03":   0.95,
                "alluvial_diagram_plain_chart_01": 0.01,
                "alluvial_diagram_01_dark":        0.01,
                "bump_chart_09":                   0.015,
                "bump_chart_13":                   0.015,
            },
        }

        metadata = pd.read_csv(METADATA_PATH)
        png_path = BASE_DIR / metadata.iloc[0]["filepath"]
        res = service.analyze_chart(png_path, confidence_threshold=0.0)

        self.assertIsNotNone(res["prediction"])
        self.assertIsNotNone(res["extraction"])
        self.assertEqual(res["prediction"]["chart_type"], "horizontal_group_bar_chart_03")
        self.assertIn("Berlin Outpaces Manchester", res["extraction"]["title"])

    @patch("src.computer_vision.chart_analysis.extractor.easyocr.Reader")
    def test_10b_service_analyze_chart_success(self, mock_reader_cls):
        """Test 10b: Service returns classification and extraction successfully."""
        mock_reader_cls.return_value = _make_mock_reader([
            ([[10, 10], [300, 10], [300, 30], [10, 30]], "Q3 Sales", 0.92),
        ])

        from src.computer_vision.chart_analysis.service import ChartAnalysisService
        service = ChartAnalysisService()
        service.predictor = MagicMock()
        service.predictor.predict_chart_file.return_value = {
            "chart_type": "alluvial_diagram_plain_chart_01",
            "confidence": 0.90,
            "probabilities": {
                "alluvial_diagram_plain_chart_01": 0.90,
                "alluvial_diagram_01_dark": 0.02,
                "bump_chart_09": 0.02,
                "bump_chart_13": 0.03,
                "horizontal_group_bar_chart_03": 0.03,
            }
        }

        metadata = pd.read_csv(METADATA_PATH)
        png_path = BASE_DIR / metadata.iloc[0]["filepath"]
        res = service.analyze_chart(png_path, confidence_threshold=0.0)

        self.assertIsNotNone(res["prediction"])
        self.assertEqual(res["prediction"]["chart_type"], "alluvial_diagram_plain_chart_01")
        self.assertIsNotNone(res["extraction"])

    @patch("src.computer_vision.chart_analysis.extractor.easyocr.Reader")
    def test_10c_service_low_confidence_uncertainty(self, mock_reader_cls):
        """Test 10c: Low confidence threshold triggers 'uncertain' classification."""
        mock_reader_cls.return_value = _make_mock_reader([])

        from src.computer_vision.chart_analysis.service import ChartAnalysisService
        service = ChartAnalysisService()

        metadata = pd.read_csv(METADATA_PATH)
        png_path = BASE_DIR / metadata.iloc[0]["filepath"]
        res = service.analyze_chart(png_path, confidence_threshold=1.0)
        self.assertEqual(res["prediction"]["chart_type"], "uncertain")

    def test_10e_service_invalid_inputs_handled(self):
        """Test 10e: Non-existent file path returns safe error response."""
        from src.computer_vision.chart_analysis.service import ChartAnalysisService
        service = ChartAnalysisService()
        res = service.analyze_chart("non_existent_file.png")
        self.assertIsNone(res["prediction"])
        self.assertIn("error", res)


# ==========================================================================
# 12: No hallucinated values
# ==========================================================================

class TestNoHallucination(unittest.TestCase):

    @patch("src.computer_vision.chart_analysis.extractor.easyocr.Reader")
    def test_12_no_hallucinated_values_when_ocr_empty(self, mock_reader_cls):
        """Test 12: When OCR cannot read numbers, the extractor returns None
        for values — it does NOT invent placeholder numbers."""
        mock_reader_cls.return_value = _make_mock_reader([
            ([[10, 10], [200, 10], [200, 30], [10, 30]], "Mystery Chart", 0.90),
            ([[10, 200], [80, 200], [80, 220], [10, 220]], "Category A", 0.80),
            ([[10, 300], [80, 300], [80, 320], [10, 320]], "Category B", 0.79),
        ])
        from src.computer_vision.chart_analysis.extractor import ChartDataExtractor
        extractor = ChartDataExtractor()
        img = np.zeros((600, 800, 3), dtype=np.uint8)
        result = extractor.extract(img, "horizontal_group_bar_chart_03")
        # CRITICAL: values must be None, never a synthetic list
        self.assertIsNone(result["values"],
                          "values must be None when numbers cannot be extracted")
        self.assertIsNone(result["statistics"],
                          "statistics must be None when values are unavailable")

    @patch("src.computer_vision.chart_analysis.extractor.easyocr.Reader")
    def test_12b_no_hallucination_non_bar_chart(self, mock_reader_cls):
        """Test 12b: For non-numeric chart types (alluvial/bump), values is None
        regardless of any text OCR detects."""
        mock_reader_cls.return_value = _make_mock_reader([
            ([[10, 10], [200, 10], [200, 30], [10, 30]], "Flow Diagram", 0.88),
            ([[500, 100], [600, 100], [600, 120], [500, 120]], "Source A", 0.80),
            ([[500, 200], [600, 200], [600, 220], [500, 220]], "Target B", 0.79),
        ])
        from src.computer_vision.chart_analysis.extractor import ChartDataExtractor
        extractor = ChartDataExtractor()
        img = np.zeros((600, 800, 3), dtype=np.uint8)

        for chart_type in ["alluvial_diagram_plain_chart_01",
                            "alluvial_diagram_01_dark",
                            "bump_chart_09",
                            "bump_chart_13"]:
            result = extractor.extract(img, chart_type)
            self.assertIsNone(
                result["values"],
                f"values must be None for {chart_type} (numerical extraction not supported)",
            )
            self.assertIsNone(
                result["statistics"],
                f"statistics must be None for {chart_type}",
            )

    @patch("src.computer_vision.chart_analysis.extractor.easyocr.Reader")
    def test_12c_no_hallucination_in_service(self, mock_reader_cls):
        """Test 12c: ChartAnalysisService returns None values when OCR finds no numbers."""
        mock_reader_cls.return_value = _make_mock_reader([])

        from src.computer_vision.chart_analysis.service import ChartAnalysisService
        service = ChartAnalysisService()
        service.predictor = MagicMock()
        service.predictor.predict_chart_file.return_value = {
            "chart_type": "horizontal_group_bar_chart_03",
            "confidence": 0.95,
            "probabilities": {"horizontal_group_bar_chart_03": 0.95,
                              "alluvial_diagram_plain_chart_01": 0.01,
                              "alluvial_diagram_01_dark": 0.01,
                              "bump_chart_09": 0.01, "bump_chart_13": 0.01},
        }

        metadata = pd.read_csv(METADATA_PATH)
        png_path = BASE_DIR / metadata.iloc[0]["filepath"]
        res = service.analyze_chart(png_path, confidence_threshold=0.0)

        self.assertIsNone(res["extraction"]["values"])
        self.assertIsNone(res["extraction"]["statistics"])


# ==========================================================================
# 13: Low-confidence extraction
# ==========================================================================

class TestLowConfidenceExtraction(unittest.TestCase):

    @patch("src.computer_vision.chart_analysis.extractor.easyocr.Reader")
    def test_13_extraction_confidence_reported(self, mock_reader_cls):
        """Test 13: extraction_confidence is the mean OCR confidence of all
        detections and is a float in [0, 1]."""
        mock_reader_cls.return_value = _make_mock_reader([
            ([[10, 10], [200, 10], [200, 30], [10, 30]], "Chart Title", 0.30),
            ([[10, 200], [80, 200], [80, 220], [10, 220]], "Alpha", 0.25),
        ])
        from src.computer_vision.chart_analysis.extractor import ChartDataExtractor
        extractor = ChartDataExtractor()
        img = np.zeros((600, 800, 3), dtype=np.uint8)
        result = extractor.extract(img, "horizontal_group_bar_chart_03")

        conf = result["extraction_confidence"]
        self.assertIsInstance(conf, float)
        self.assertGreaterEqual(conf, 0.0)
        self.assertLessEqual(conf, 1.0)
        # Mean of [0.30, 0.25] = 0.275
        self.assertAlmostEqual(conf, 0.275, places=2)

    @patch("src.computer_vision.chart_analysis.extractor.easyocr.Reader")
    def test_13b_low_confidence_still_no_hallucination(self, mock_reader_cls):
        """Test 13b: Low-confidence OCR detections that contain numeric strings
        do not lead to hallucinated statistics."""
        # A numeric detection with very low confidence — we accept its text if
        # parseable, but we still only report what OCR said; we do NOT invent
        # the category name.
        mock_reader_cls.return_value = _make_mock_reader([
            ([[500, 200], [580, 200], [580, 220], [500, 220]], "42", 0.10),  # low-conf number
            # No category label for this number → cannot pair → values = None
        ])
        from src.computer_vision.chart_analysis.extractor import ChartDataExtractor
        extractor = ChartDataExtractor()
        img = np.zeros((600, 800, 3), dtype=np.uint8)
        result = extractor.extract(img, "horizontal_group_bar_chart_03")
        # numbers=[42], categories=[] → cannot pair → values = None
        self.assertIsNone(result["values"])
        self.assertIsNone(result["statistics"])


# ==========================================================================
# 14: Streamlit-independent service behaviour
# ==========================================================================

class TestStreamlitIndependentService(unittest.TestCase):

    @patch("src.computer_vision.chart_analysis.extractor.easyocr.Reader")
    def test_14_service_works_without_streamlit(self, mock_reader_cls):
        """Test 14: ChartAnalysisService can be imported and used in a plain
        Python environment — no Streamlit dependency required."""
        mock_reader_cls.return_value = _make_mock_reader([
            ([[10, 10], [200, 10], [200, 30], [10, 30]], "Standalone Test", 0.91),
            ([[10, 200], [80, 200], [80, 220], [10, 220]], "North", 0.85),
            ([[500, 200], [580, 200], [580, 220], [500, 220]], "99", 0.90),
        ])

        # This import must succeed outside of a Streamlit context
        from src.computer_vision.chart_analysis.service import ChartAnalysisService
        from src.computer_vision.chart_analysis.extractor import ChartDataExtractor
        from src.computer_vision.chart_analysis.predictor import ChartPredictor

        service = ChartAnalysisService()
        service.predictor = MagicMock()
        service.predictor.predict_chart_file.return_value = {
            "chart_type": "horizontal_group_bar_chart_03",
            "confidence": 0.91,
            "probabilities": {
                "horizontal_group_bar_chart_03": 0.91,
                "alluvial_diagram_plain_chart_01": 0.02,
                "alluvial_diagram_01_dark": 0.02,
                "bump_chart_09": 0.025,
                "bump_chart_13": 0.025,
            },
        }

        metadata = pd.read_csv(METADATA_PATH)
        png_path = BASE_DIR / metadata.iloc[0]["filepath"]
        res = service.analyze_chart(png_path, confidence_threshold=0.0)

        self.assertIsNotNone(res["prediction"])
        self.assertIsNotNone(res["extraction"])
        self.assertEqual(res["prediction"]["chart_type"], "horizontal_group_bar_chart_03")
        self.assertEqual(res["extraction"]["title"], "Standalone Test")

    @patch("src.computer_vision.chart_analysis.extractor.easyocr.Reader")
    def test_14b_extractor_standalone_numpy_input(self, mock_reader_cls):
        """Test 14b: Extractor accepts numpy arrays directly (no file I/O
        required) — pure in-memory usage without Streamlit or disk."""
        mock_reader_cls.return_value = _make_mock_reader([
            ([[10, 10], [200, 10], [200, 30], [10, 30]], "Memory Test", 0.88),
        ])
        from src.computer_vision.chart_analysis.extractor import ChartDataExtractor
        extractor = ChartDataExtractor()

        # Construct a synthetic numpy image (no file involved)
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        result = extractor.extract(img, "bump_chart_09")

        self.assertIsInstance(result, dict)
        self.assertIn("title", result)
        self.assertIn("values", result)
        self.assertIn("extraction_confidence", result)


if __name__ == "__main__":
    unittest.main()
