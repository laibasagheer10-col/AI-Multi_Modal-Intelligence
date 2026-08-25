import os
import cv2
import numpy as np
import logging
from typing import List, Dict, Any

try:
    import pandas as pd
except Exception as exc:
    pd = None
    logger = None

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("Utils")

if pd is None:
    logger.warning("pandas could not be imported; using list-based fallback for table export.")

# Distinct color scheme for graph components (BGR format)
COLOR_PALETTE = {
    'Title': (120, 40, 250),          # Soft purple
    'X-axis': (50, 180, 50),          # Green
    'Y-axis': (180, 50, 50),          # Blue
    'Plot Area': (200, 200, 200),      # Light Gray
    'Legend': (0, 165, 255),          # Orange
    'Tick Labels': (15, 120, 240),     # Yellow-Orange
    'Bars': (255, 0, 128),            # Pink-red
    'Line': (0, 255, 255),            # Yellow
    'Scatter Points': (0, 250, 150),   # Mint
    'Pie Chart': (150, 150, 0),        # Cyan/Teal
}

DEFAULT_COLOR = (128, 128, 128)

def draw_detections(image: np.ndarray, detections: List[Dict[str, Any]]) -> np.ndarray:
    """
    Draws styled bounding boxes, class labels, and confidence tags on the image.
    """
    canvas = image.copy()
    
    for det in detections:
        box = det['box']
        cls_name = det['class_name']
        conf = det.get('confidence', 1.0)
        
        # Select color
        color = COLOR_PALETTE.get(cls_name, DEFAULT_COLOR)
        
        # Draw bounding box
        cv2.rectangle(canvas, (box[0], box[1]), (box[2], box[3]), color, 2)
        
        # Prepare label tag
        label_text = f"{cls_name} ({conf:.2f})"
        
        # Get text size to draw background tag rectangle
        (text_width, text_height), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        tag_ymin = max(0, box[1] - text_height - 6)
        tag_ymax = box[1]
        
        # Draw background tag rectangle
        cv2.rectangle(canvas, (box[0], tag_ymin), (box[0] + text_width + 8, tag_ymax), color, -1)
        
        # Draw label text (white or dark depending on color brightness, default white)
        cv2.putText(canvas, label_text, (box[0] + 4, box[1] - 4), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
                    
    return canvas

def draw_extracted_data(image: np.ndarray, data_points: List[Dict[str, Any]], graph_type: str) -> np.ndarray:
    """
    Overlays detected data nodes (dots, bar peaks, slice vectors) and estimates directly on the image
    to visually demonstrate value-extraction alignment.
    """
    canvas = image.copy()
    
    for dp in data_points:
        coords = dp.get("pixel_coords", [0, 0])
        val = dp.get("value", 0.0)
        lbl = dp.get("label", "")
        
        cx, cy = coords[0], coords[1]
        if cx == 0 and cy == 0:
            continue # Skip pie slices with no specific center coordinate
            
        # Draw marker (cross/circle)
        cv2.circle(canvas, (cx, cy), 6, (0, 0, 255), -1) # Red fill
        cv2.circle(canvas, (cx, cy), 8, (255, 255, 255), 2) # White outline
        
        # Text to display
        display_str = f"{lbl}: {val}"
        
        # Draw text overlay offset slightly above/beside marker
        cv2.putText(canvas, display_str, (cx + 10, cy - 5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 150), 2, cv2.LINE_AA)
        cv2.putText(canvas, display_str, (cx + 10, cy - 5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                    
    return canvas

def save_output_image(image: np.ndarray, name: str, folder: str = 'outputs') -> str:
    """
    Saves the output image to the output folder.
    """
    os.makedirs(folder, exist_ok=True)
    out_path = os.path.join(folder, name)
    cv2.imwrite(out_path, image)
    logger.info(f"Saved visualization output to {out_path}")
    return out_path

def convert_to_dataframe(data_points: List[Dict[str, Any]]):
    """
    Converts list of extracted data point dictionaries to a tabular structure.
    When pandas is available, it returns a pandas DataFrame; otherwise it returns
    a list of dictionaries for downstream display/export.
    """
    if not data_points:
        if pd is not None:
            return pd.DataFrame(columns=["Index", "Label", "Value"])
        return []

    records = []
    for dp in data_points:
        records.append({
            "Index": dp["id"],
            "Label": dp["label"],
            "Value": dp["value"]
        })

    if pd is not None:
        return pd.DataFrame(records, columns=["Index", "Label", "Value"])
    return records


def dataframe_to_csv(dataframe) -> str:
    """
    Converts a dataframe-like object or list-of-dicts into CSV text.
    """
    if hasattr(dataframe, "to_csv"):
        return dataframe.to_csv(index=False)

    import csv
    import io

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=["Index", "Label", "Value"])
    writer.writeheader()
    for row in dataframe:
        writer.writerow(row)
    return buffer.getvalue()

def create_directory_structure():
    """
    Generates folder placeholders for models, outputs, dataset, etc.
    """
    dirs = ['models', 'outputs', 'images', 'dataset/images', 'dataset/labels']
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        logger.info(f"Verified folder exists: {d}")
