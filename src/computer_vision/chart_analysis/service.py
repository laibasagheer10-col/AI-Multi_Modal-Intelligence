from pathlib import Path
from src.computer_vision.chart_analysis.predictor import ChartPredictor, SELECTED_CLASSES
from src.computer_vision.chart_analysis.extractor import ChartDataExtractor, DISPLAY_NAMES

BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent


class ChartAnalysisService:
    """
    Focused Chart Analysis Service:
    - MobileNetV2 layout classification
    - EasyOCR text and numerical data extraction
    - Statistical computations and layout parsing
    (No LLM, no chatbot, no RAG dependencies)
    """
    def __init__(self, predictor=None, extractor=None):
        self.predictor = predictor or ChartPredictor()
        self.extractor = extractor or ChartDataExtractor()

    def analyze_chart(self, image, confidence_threshold=0.60):
        """
        Runs chart layout classification followed by OCR data extraction.
        
        Returns:
            dict: {
                "prediction": dict (chart_type, confidence, probabilities),
                "extraction": dict (title, axis labels, categories, values, stats, warnings)
            }
        """
        # 1. Run classifier inference
        try:
            if isinstance(image, (str, Path)):
                prediction = self.predictor.predict_chart_file(image, confidence_threshold=confidence_threshold)
            else:
                prediction = self.predictor.predict_chart(image, confidence_threshold=confidence_threshold)
        except Exception as e:
            return {
                "prediction": None,
                "extraction": None,
                "error": f"Error during chart classification: {str(e)}"
            }

        # 2. Run OCR & visual data extraction
        try:
            extraction = self.extractor.extract(image, prediction["chart_type"])
        except Exception as e:
            extraction = {
                "title": None,
                "x_axis_label": None,
                "y_axis_label": None,
                "categories": [],
                "values": None,
                "percentages": [],
                "legend": [],
                "raw_text": [],
                "extraction_confidence": 0.0,
                "statistics": None,
                "warnings": [f"Extraction error: {str(e)}"]
            }

        return {
            "prediction": prediction,
            "extraction": extraction
        }
