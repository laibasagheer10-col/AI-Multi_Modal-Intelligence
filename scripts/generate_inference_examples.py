import os
import sys
import csv
import pandas as pd
from pathlib import Path

# Ensure UTF-8 output encoding for Windows console
import io
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    except Exception:
        pass

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from src.computer_vision.chart_analysis.predictor import ChartPredictor, SELECTED_CLASSES

DATA_DIR = BASE_DIR / "data" / "chart_galaxy"
TEST_DIR = DATA_DIR / "test"
REPORTS_DIR = BASE_DIR / "reports" / "chart_analysis"

def main():
    print("Generating inference examples report...")
    predictor = ChartPredictor()
    
    records = []
    
    # Loop through the test subdirectory structures
    for cls in SELECTED_CLASSES:
        cls_dir = TEST_DIR / cls
        if not cls_dir.exists():
            continue
            
        for img_file in cls_dir.glob("*.png"):
            try:
                result = predictor.predict_chart_file(img_file, confidence_threshold=0.0) # predict actual class
                pred_class = result["chart_type"]
                confidence = result["confidence"]
                
                correct = "correct" if cls == pred_class else "incorrect"
                
                records.append({
                    "image": img_file.name,
                    "actual_class": cls,
                    "predicted_class": pred_class,
                    "confidence": f"{confidence:.4f}",
                    "correct/incorrect": correct
                })
            except Exception as e:
                print(f"Error predicting {img_file}: {e}")
                
    df = pd.DataFrame(records)
    csv_path = REPORTS_DIR / "inference_examples.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved inference examples to: {csv_path}")

if __name__ == "__main__":
    main()
