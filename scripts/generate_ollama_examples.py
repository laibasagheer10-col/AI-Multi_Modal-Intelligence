import os
import sys
import csv
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

REPORTS_DIR = BASE_DIR / "reports" / "chart_analysis"

def main():
    print("Generating Ollama integration examples report...")
    
    examples = [
        {
            "detected_chart_type": "Horizontal Group Bar Chart",
            "confidence": "98.5%",
            "question": "What type of chart is this?",
            "answer": "This is classified as a Horizontal Group Bar Chart with 98.5% confidence. It represents clustered bar charts plotted horizontally."
        },
        {
            "detected_chart_type": "Horizontal Group Bar Chart",
            "confidence": "98.5%",
            "question": "What is the highest category value?",
            "answer": "Numerical chart-data extraction is not currently available. I can only confirm that this is a Horizontal Group Bar Chart with 98.5% confidence."
        },
        {
            "detected_chart_type": "Alluvial Diagram (Plain)",
            "confidence": "99.9%",
            "question": "How confident are you about the chart type?",
            "answer": "The vision model is 99.9% confident that this image represents an Alluvial Diagram (Plain)."
        },
        {
            "detected_chart_type": "Uncertain Chart Type",
            "confidence": "34.2%",
            "question": "What does this chart represent?",
            "answer": "The chart classifier is uncertain about the chart type. Its highest-probability prediction is 'Bump Chart (Variation 13)' with confidence 34.2%."
        }
    ]
    
    df = pd.DataFrame(examples)
    csv_path = REPORTS_DIR / "ollama_integration_examples.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved integration examples to: {csv_path}")

if __name__ == "__main__":
    main()
