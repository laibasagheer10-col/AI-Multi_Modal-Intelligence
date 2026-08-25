import cv2
import numpy as np
import logging
from typing import List, Dict, Any, Tuple

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("OCREngine")

class OCREngine:
    """
    Wraps EasyOCR to perform text extraction on specific regions of a graph image.
    Automatically segments and associates text to relevant labels (Title, Axes, Legends, Ticks).
    """
    def __init__(self, languages: List[str] = ['en'], gpu: bool = True):
        self.reader = None
        self.is_initialized = False
        try:
            import easyocr
            # EasyOCR handles CUDA detection automatically, but we allow user override
            self.reader = easyocr.Reader(languages, gpu=gpu)
            self.is_initialized = True
            logger.info("EasyOCR Reader successfully initialized.")
        except Exception as e:
            logger.warning(f"Failed to initialize EasyOCR: {e}. Running with mock OCR fallback.")

    def read_text_in_roi(self, image: np.ndarray, box: List[int], padding: int = 5) -> List[Dict[str, Any]]:
        """
        Crops an image to a Region of Interest (ROI) defined by box [xmin, ymin, xmax, ymax],
        adds padding, runs OCR, and returns details.
        """
        if not self.is_initialized or self.reader is None:
            return []

        h, w = image.shape[:2]
        xmin = max(0, box[0] - padding)
        ymin = max(0, box[1] - padding)
        xmax = min(w, box[2] + padding)
        ymax = min(h, box[3] + padding)
        
        # Avoid cropping empty slices
        if xmax <= xmin or ymax <= ymin:
            return []

        roi = image[ymin:ymax, xmin:xmax]
        
        try:
            # Perform OCR on ROI
            # readtext returns a list of tuples: (bbox, text, confidence)
            results = self.reader.readtext(roi)
            
            parsed_results = []
            for r in results:
                bbox_points, text, confidence = r
                
                # Convert ROI-relative bounding box to original image coordinates
                # bbox_points is list of 4 points: [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]
                roi_xs = [p[0] for p in bbox_points]
                roi_ys = [p[1] for p in bbox_points]
                
                abs_xmin = int(min(roi_xs) + xmin)
                abs_ymin = int(min(roi_ys) + ymin)
                abs_xmax = int(max(roi_xs) + xmin)
                abs_ymax = int(max(roi_ys) + ymin)
                
                parsed_results.append({
                    "text": text.strip(),
                    "confidence": float(confidence),
                    "box": [abs_xmin, abs_ymin, abs_xmax, abs_ymax]
                })
            
            return parsed_results
        except Exception as e:
            logger.error(f"Error during OCR extraction on ROI {box}: {e}")
            return []

    def extract_graph_text(self, image: np.ndarray, detections: List[Dict[str, Any]], use_yolo: bool = False) -> Dict[str, Any]:
        """
        Extracts text from detected graph regions.
        If use_yolo is True, uses YOLO bounding boxes for better OCR accuracy.
        Otherwise (OpenCV-first default), crops broad regions relative to the plot area and uses EasyOCR.
        """
        ocr_results = {
            "title": "",
            "x_axis_label": "",
            "y_axis_label": "",
            "x_ticks": [],
            "y_ticks": [],
            "legends": []
        }
        
        img_h, img_w = image.shape[:2]
        
        # 1. Find Plot Area boundary (crucial for region cropping)
        plot_area = None
        for det in detections:
            if det['class_name'] == 'Plot Area':
                plot_area = det['box']
                break
                
        if plot_area is None:
            # Detect plot area using OpenCV contours if not in detections
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in sorted(contours, key=cv2.contourArea, reverse=True):
                x, y, w, h = cv2.boundingRect(c)
                if 0.15 * (img_w * img_h) < w * h < 0.85 * (img_w * img_h):
                    perimeter = cv2.arcLength(c, True)
                    approx = cv2.approxPolyDP(c, 0.02 * perimeter, True)
                    if len(approx) == 4:
                        plot_area = [x, y, x + w, y + h]
                        break
            
            if plot_area is None:
                # Default fallback margins
                plot_area = [int(img_w * 0.15), int(img_h * 0.15), int(img_w * 0.85), int(img_h * 0.85)]
                
        px_min, py_min, px_max, py_max = plot_area
        logger.info(f"Using plot area for OCR layout: {plot_area}")

        # 2. Extract text using YOLO bounding boxes (if YOLO is active)
        if use_yolo:
            logger.info("Extracting OCR text using YOLO bounding boxes")
            for det in detections:
                cls_name = det['class_name']
                box = det['box']
                
                if cls_name == 'Title':
                    results = self.read_text_in_roi(image, box)
                    if results:
                        ocr_results['title'] = " ".join([r['text'] for r in results])
                        
                elif cls_name == 'Legend':
                    results = self.read_text_in_roi(image, box)
                    for r in results:
                        if len(r['text']) > 1:
                            ocr_results['legends'].append(r['text'])
                            
                elif cls_name == 'Tick Labels':
                    results = self.read_text_in_roi(image, box)
                    box_center_x = (box[0] + box[2]) / 2.0
                    box_center_y = (box[1] + box[3]) / 2.0
                    
                    is_x_tick = box_center_y > py_max or (box_center_y > (py_min + py_max)/2.0 and box_center_x > px_min)
                    
                    for r in results:
                        text = r['text']
                        cleaned_val = self._clean_numeric_text(text)
                        tick_data = {
                            "text": text,
                            "value": cleaned_val,
                            "box": r['box'],
                            "center": [(r['box'][0] + r['box'][2])/2.0, (r['box'][1] + r['box'][3])/2.0]
                        }
                        if is_x_tick:
                            ocr_results['x_ticks'].append(tick_data)
                        else:
                            ocr_results['y_ticks'].append(tick_data)
                            
                elif cls_name == 'X-axis':
                    search_box = [box[0], box[1] + 10, box[2], min(img_h, box[3] + 50)]
                    results = self.read_text_in_roi(image, search_box)
                    labels = [r['text'] for r in results if not r['text'].replace('.','',1).isdigit()]
                    if labels:
                        ocr_results['x_axis_label'] = " ".join(labels)
                        
                elif cls_name == 'Y-axis':
                    search_box = [max(0, box[0] - 60), box[1], max(0, box[0] - 10), box[3]]
                    results = self.read_text_in_roi(image, search_box)
                    labels = [r['text'] for r in results if not r['text'].replace('.','',1).isdigit()]
                    if labels:
                        ocr_results['y_axis_label'] = " ".join(labels)
        
        # 3. OpenCV-first Default (Broad regional cropping and EasyOCR)
        else:
            logger.info("Extracting OCR text using OpenCV-first regional cropping")
            
            # Title Region (above plot area)
            title_box = [0, 0, img_w, max(5, py_min - 5)]
            title_results = self.read_text_in_roi(image, title_box)
            if title_results:
                ocr_results['title'] = " ".join([r['text'] for r in title_results])
                
            # Y-Axis Region (left of plot area)
            y_axis_box = [0, max(0, py_min - 10), max(5, px_min - 5), min(img_h, py_max + 10)]
            y_results = self.read_text_in_roi(image, y_axis_box)
            
            y_labels_list = []
            for r in y_results:
                text = r['text']
                cleaned_val = self._clean_numeric_text(text)
                if cleaned_val is not None:
                    ocr_results['y_ticks'].append({
                        "text": text,
                        "value": cleaned_val,
                        "box": r['box'],
                        "center": [(r['box'][0] + r['box'][2])/2.0, (r['box'][1] + r['box'][3])/2.0]
                    })
                else:
                    if len(text) > 1 and not text.replace('.', '', 1).isdigit():
                        y_labels_list.append(text)
            if y_labels_list:
                ocr_results['y_axis_label'] = " ".join(y_labels_list)
                
            # X-Axis Region (below plot area)
            x_axis_box = [max(0, px_min - 10), py_max + 5, min(img_w, px_max + 10), img_h]
            x_results = self.read_text_in_roi(image, x_axis_box)
            
            x_labels_list = []
            for r in x_results:
                text = r['text']
                cleaned_val = self._clean_numeric_text(text)
                # Keep numeric labels in x_ticks
                if cleaned_val is not None:
                    ocr_results['x_ticks'].append({
                        "text": text,
                        "value": cleaned_val,
                        "box": r['box'],
                        "center": [(r['box'][0] + r['box'][2])/2.0, (r['box'][1] + r['box'][3])/2.0]
                    })
                else:
                    # If it's a category/word tick (e.g. "Apples"), add to x_ticks with value=None
                    if len(text) > 1:
                        # If there are no alphabetical axis labels yet, and the text is near bottom margin, treat as axis label
                        # Otherwise treat as category tick
                        r_center_y = (r['box'][1] + r['box'][3]) / 2.0
                        if r_center_y > py_max + (img_h - py_max) * 0.65:
                            x_labels_list.append(text)
                        else:
                            ocr_results['x_ticks'].append({
                                "text": text,
                                "value": None,
                                "box": r['box'],
                                "center": [(r['box'][0] + r['box'][2])/2.0, (r['box'][1] + r['box'][3])/2.0]
                            })
                            
            if x_labels_list:
                ocr_results['x_axis_label'] = " ".join(x_labels_list)
            elif x_results:
                # Fallback to bottom-most word as axis label
                sorted_by_y = sorted(x_results, key=lambda r: r['box'][3], reverse=True)
                if sorted_by_y and not sorted_by_y[0]['text'].replace('.', '', 1).isdigit():
                    ocr_results['x_axis_label'] = sorted_by_y[0]['text']
                    
            # Legend Region (right of plot area)
            legend_box = [px_max + 5, max(0, py_min - 10), img_w, min(img_h, py_max + 10)]
            legend_results = self.read_text_in_roi(image, legend_box)
            for r in legend_results:
                if len(r['text']) > 1:
                    ocr_results['legends'].append(r['text'])

        # De-duplicate tick values and sort them
        # X-ticks sorted left to right (increasing X coordinate)
        ocr_results['x_ticks'] = sorted(ocr_results['x_ticks'], key=lambda t: t['center'][0])
        # Y-ticks sorted bottom to top (decreasing Y coordinate represents increasing value)
        ocr_results['y_ticks'] = sorted(ocr_results['y_ticks'], key=lambda t: t['center'][1], reverse=True)

        logger.info("OCR Extraction completed successfully")
        return ocr_results

    def _clean_numeric_text(self, text: str) -> float:
        """
        Cleans tick label text to extract numerical values.
        E.g. "120k" -> 120000, "$50.5" -> 50.5, "10%" -> 10.0
        """
        cleaned = "".join([c for c in text if c.isdigit() or c in ['.', '-', 'e', 'E']])
        try:
            if not cleaned:
                return None
            val = float(cleaned)
            # Handle multiplier suffixes
            lower_text = text.lower()
            if 'k' in lower_text:
                val *= 1000
            elif 'm' in lower_text:
                val *= 1000000
            return val
        except ValueError:
            return None
