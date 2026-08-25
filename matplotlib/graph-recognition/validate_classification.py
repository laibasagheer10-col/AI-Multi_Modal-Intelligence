import os
import glob
from preprocessing import ImagePreprocessor
from detector import GraphDetector
from ocr_engine import OCREngine
from rule_engine import RuleEngine

preprocessor = ImagePreprocessor()
detector = GraphDetector(model_path='models/best.pt')
ocr_engine = OCREngine()
rule_engine = RuleEngine()

for path in sorted(glob.glob('images/*.png')):
    name = os.path.basename(path)
    preproc = preprocessor.run_full_pipeline(path)
    detections = detector.detect(preproc['resized'])
    ocr_res = ocr_engine.extract_graph_text(preproc['resized'], detections, use_yolo=detector.use_yolo)
    classification = rule_engine.classify_graph_type(preproc, ocr_res, detections, use_yolo=detector.use_yolo)
    print(name, '->', classification['graph_type'], classification['confidence'])
