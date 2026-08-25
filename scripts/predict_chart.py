import os
import sys
import json
import argparse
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

from src.computer_vision.chart_analysis.predictor import ChartPredictor

def main():
    parser = argparse.ArgumentParser(description="Predict chart type for an image.")
    parser.add_argument("image_path", type=str, help="Path to the chart image.")
    parser.add_argument("--threshold", type=float, default=0.60, help="Confidence threshold (usability cutoff).")
    parser.add_argument("--output", type=str, default=None, help="Path to save prediction output JSON.")
    
    args = parser.parse_args()
    
    image_path = Path(args.image_path)
    if not image_path.exists():
        print(f"Error: File '{args.image_path}' does not exist.")
        sys.exit(1)
        
    print(f"Initializing ChartPredictor and running inference on '{args.image_path}'...\n")
    
    try:
        predictor = ChartPredictor()
        result = predictor.predict_chart_file(image_path, confidence_threshold=args.threshold)
    except Exception as e:
        print(f"Inference error: {e}")
        sys.exit(1)
        
    chart_type = result["chart_type"]
    confidence = result["confidence"]
    probabilities = result["probabilities"]
    
    # Sort probabilities for ranking output
    sorted_probs = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
    
    print("Chart Type:")
    print(f"{chart_type}\n")
    
    print("Confidence:")
    print(f"{confidence:.1%}\n")
    
    print("Top Predictions:")
    for idx, (cls, prob) in enumerate(sorted_probs, 1):
        print(f"{idx}. {cls} — {prob:.1%}")
        
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        output_data = {
            "image_path": str(image_path.resolve()),
            "predicted_class": chart_type,
            "confidence": confidence,
            "probabilities": probabilities
        }
        
        try:
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(output_data, f, indent=2, ensure_ascii=False)
            print(f"\nPrediction saved to: {output_path}")
        except Exception as e:
            print(f"\nError saving prediction output to '{args.output}': {e}")

if __name__ == "__main__":
    main()
