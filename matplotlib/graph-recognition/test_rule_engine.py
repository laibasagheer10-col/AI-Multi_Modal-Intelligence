from pathlib import Path
from rule_engine import RuleEngine
from preprocessing import ImagePreprocessor
from detector import GraphDetector
from ocr_engine import OCREngine


def test_sample_chart_classification():
    pre = ImagePreprocessor()
    det = GraphDetector()
    ocr = OCREngine(gpu=False)
    engine = RuleEngine()

    expected = {
        'bar_chart.png': 'Bar Chart',
        'line_chart.png': 'Line Chart',
        'scatter_plot.png': 'Scatter Plot',
        'pie_chart.png': 'Pie Chart',
        'histogram.png': 'Histogram',
        'box_plot.png': 'Box Plot',
    }

    for name, expected_type in expected.items():
        image_path = Path(__file__).parent / 'images' / name
        if not image_path.exists():
            image_path = Path('images') / name
        img = pre.read_image(str(image_path))
        proc = pre.run_full_pipeline(img)
        detections = det.detect(img, confidence_threshold=0.25)
        ocr_results = ocr.extract_graph_text(img, detections, use_yolo=False)
        result = engine.classify_graph_type(proc, ocr_results=ocr_results, detections=detections)
        assert result['graph_type'] == expected_type, (name, result)
