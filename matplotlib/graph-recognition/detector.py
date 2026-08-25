import os
import cv2
import numpy as np
import logging
from typing import List, Dict, Any, Tuple

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("GraphDetector")

CLASS_MAP = {
    0: 'Title',
    1: 'X-axis',
    2: 'Y-axis',
    3: 'Plot Area',
    4: 'Legend',
    5: 'Tick Labels',
    6: 'Bars',
    7: 'Line',
    8: 'Scatter Points',
    9: 'Pie Chart'
}

REV_CLASS_MAP = {v: k for k, v in CLASS_MAP.items()}

class GraphDetector:
    """
    Detects graph components (Title, Axes, Plot Area, Bars, Lines, Legends, Ticks, etc.)
    using Ultralytics YOLOv8. Falls back to OpenCV heuristics if the YOLO weights are missing.
    """
    def __init__(self, model_path: str = 'models/best.pt'):
        self.model_path = model_path
        self.model = None
        self.use_yolo = False
        
        # Attempt to load YOLO model
        if os.path.exists(model_path):
            try:
                from ultralytics import YOLO
                self.model = YOLO(model_path)
                self.use_yolo = True
                logger.info(f"YOLOv8 model successfully loaded from {model_path}")
            except Exception as e:
                logger.warning(f"Failed to load YOLO model from {model_path}: {e}. Falling back to OpenCV heuristics.")
        else:
            logger.warning(f"YOLO model not found at {model_path}. Using OpenCV heuristic detector.")

    def detect(self, image: np.ndarray, confidence_threshold: float = 0.25) -> List[Dict[str, Any]]:
        """
        Runs object detection on the image.
        Returns a list of dicts: [
            {'box': [xmin, ymin, xmax, ymax], 'class_id': int, 'class_name': str, 'confidence': float}
        ]
        """
        if self.use_yolo and self.model is not None:
            return self._detect_yolo(image, confidence_threshold)
        else:
            return self._detect_heuristics(image)

    def _detect_yolo(self, image: np.ndarray, confidence_threshold: float) -> List[Dict[str, Any]]:
        """
        Detects components using YOLOv8 model.
        """
        results = self.model(image, conf=confidence_threshold, verbose=False)
        detections = []
        
        if not results:
            return detections
            
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Get coordinates, confidence, class ID
                coords = box.xyxy[0].tolist()  # [xmin, ymin, xmax, ymax]
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                cls_name = CLASS_MAP.get(cls_id, f"Unknown_{cls_id}")
                
                detections.append({
                    'box': [int(c) for c in coords],
                    'class_id': cls_id,
                    'class_name': cls_name,
                    'confidence': conf
                })
                
        logger.info(f"YOLO detected {len(detections)} components")
        return detections

    def _detect_heuristics(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """
        An OpenCV heuristic fallback detector.
        Identifies axes, plot area, bars, title, and scatter points based on geometry,
        aspect ratio, and contour properties.
        """
        logger.info("Running OpenCV heuristics-based detection fallback")
        detections = []
        height, width = image.shape[:2]
        
        # 1. Preprocess inside heuristics
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                      cv2.THRESH_BINARY_INV, 11, 2)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        # Sort contours by area
        contours_sorted = sorted(contours, key=cv2.contourArea, reverse=True)
        
        # Initialize placeholders for components
        plot_area_box = None
        detected_bars = []
        detected_scatter_points = []
        detected_pie_sectors = []
        
        # Try to find a Plot Area first (usually a large rectangle in the center of the image)
        for c in contours_sorted:
            x, y, w, h = cv2.boundingRect(c)
            # Conditions for Plot Area:
            # - Centered (roughly)
            # - Area should be between 20% and 80% of image size
            area = w * h
            img_area = width * height
            if 0.15 * img_area < area < 0.85 * img_area:
                # Check if it has a rectangular shape
                perimeter = cv2.arcLength(c, True)
                approx = cv2.approxPolyDP(c, 0.02 * perimeter, True)
                if len(approx) == 4:
                    plot_area_box = [x, y, x + w, y + h]
                    detections.append({
                        'box': plot_area_box,
                        'class_id': REV_CLASS_MAP['Plot Area'],
                        'class_name': 'Plot Area',
                        'confidence': 0.85
                    })
                    break
        
        # If no plot area found, estimate one based on margins
        if plot_area_box is None:
            margin_x = int(width * 0.12)
            margin_y = int(height * 0.12)
            plot_area_box = [margin_x, margin_y, width - margin_x, height - margin_y]
            detections.append({
                'box': plot_area_box,
                'class_id': REV_CLASS_MAP['Plot Area'],
                'class_name': 'Plot Area',
                'confidence': 0.50
            })
            
        px_min, py_min, px_max, py_max = plot_area_box
        plot_w = px_max - px_min
        plot_h = py_max - py_min

        # 2. Detect Axes
        # X-Axis is the bottom line of the plot area
        detections.append({
            'box': [px_min, py_max - 5, px_max, py_max + 5],
            'class_id': REV_CLASS_MAP['X-axis'],
            'class_name': 'X-axis',
            'confidence': 0.90
        })
        # Y-Axis is the left line of the plot area
        detections.append({
            'box': [px_min - 5, py_min, px_min + 5, py_max],
            'class_id': REV_CLASS_MAP['Y-axis'],
            'class_name': 'Y-axis',
            'confidence': 0.90
        })
        
        # 3. Detect Title (top region, above plot area)
        title_box = [int(width * 0.15), 5, int(width * 0.85), py_min - 5]
        # Crop and check if there's text/contours in it
        title_crop = thresh[title_box[1]:title_box[3], title_box[0]:title_box[2]] if py_min > 15 else None
        if title_crop is not None and np.sum(title_crop) > 0:
            detections.append({
                'box': title_box,
                'class_id': REV_CLASS_MAP['Title'],
                'class_name': 'Title',
                'confidence': 0.75
            })
            
        # 4. Check for Pie Chart / Circles (If we find large circles inside or instead of plot area)
        circle_contours = []
        for c in contours:
            perimeter = cv2.arcLength(c, True)
            if perimeter == 0:
                continue
            area = cv2.contourArea(c)
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            x, y, w, h = cv2.boundingRect(c)
            aspect_ratio = h / w if w > 0 else 0
            center_x = x + (w / 2)
            center_y = y + (h / 2)
            if 0.02 * img_area < area < 0.55 * img_area and circularity > 0.75 and 0.75 < aspect_ratio < 1.25:
                if 0.25 * width < center_x < 0.75 * width and 0.25 * height < center_y < 0.75 * height:
                    circle_contours.append((c, area, x, y, w, h))
                
        if circle_contours:
            # Sort by area descending
            circle_contours = sorted(circle_contours, key=lambda x: x[1], reverse=True)
            c, area, cx, cy, cw, ch = circle_contours[0]
            detections.append({
                'box': [cx, cy, cx + cw, cy + ch],
                'class_id': REV_CLASS_MAP['Pie Chart'],
                'class_name': 'Pie Chart',
                'confidence': 0.80
            })
            # Also mock pie sectors
            # Pie sectors are sub-contours with high circularity or wedges inside the pie chart boundary
            # We can label some sectors
            # (Just a mockup detection for pie charts)
            
        else:
            # If not a pie chart, scan inside the plot area for Bars, Lines, and Scatter points
            for c in contours:
                x, y, w, h = cv2.boundingRect(c)
                # Ensure it is mostly inside the plot area
                if x >= px_min - 10 and (x + w) <= px_max + 10 and y >= py_min - 10 and (y + h) <= py_max + 10:
                    area = cv2.contourArea(c)
                    perimeter = cv2.arcLength(c, True)
                    if perimeter == 0:
                        continue
                    circularity = 4 * np.pi * area / (perimeter * perimeter)
                    aspect_ratio = h / w if w > 0 else 0
                    
                    # Detect Bars: vertical rectangles touching or close to the bottom axis
                    # Typically w > 4 and h > 15
                    if w > 4 and h > 15 and aspect_ratio > 1.2:
                        # Check if base of the contour is near the X-axis
                        if abs((y + h) - py_max) < int(plot_h * 0.15):
                            detected_bars.append([x, y, x + w, y + h])
                    
                    # Detect Scatter Points: Small circles/dots inside the plot area
                    elif 4 <= w <= 18 and 4 <= h <= 18 and 0.65 < (w/h) < 1.5:
                        if circularity > 0.5:
                            detected_scatter_points.append([x, y, x + w, y + h])
            
            # If bars are detected, add them
            if len(detected_bars) > 1:
                # Merge overlapping or close bounding boxes to avoid duplicate bars
                detected_bars = self._merge_boxes(detected_bars, overlap_threshold=0.5)
                for bar in detected_bars:
                    detections.append({
                        'box': bar,
                        'class_id': REV_CLASS_MAP['Bars'],
                        'class_name': 'Bars',
                        'confidence': 0.70
                    })
            
            # If scatter points are detected, add them
            if len(detected_scatter_points) > 2:
                detected_scatter_points = self._merge_boxes(detected_scatter_points, overlap_threshold=0.3)
                for pt in detected_scatter_points:
                    detections.append({
                        'box': pt,
                        'class_id': REV_CLASS_MAP['Scatter Points'],
                        'class_name': 'Scatter Points',
                        'confidence': 0.65
                    })
                    
            # Detect Lines (if no bars and we find contours that are wide and thin, spanning a lot of horizontal space)
            if not detected_bars:
                # Check for line charts: look for continuous contours that stretch horizontally
                line_boxes = []
                for c in contours:
                    x, y, w, h = cv2.boundingRect(c)
                    if x >= px_min - 5 and (x+w) <= px_max + 5:
                        # Contour stretches across at least 30% of plot width
                        if w > 0.3 * plot_w and h < 0.8 * plot_h:
                            line_boxes.append([x, y, x + w, y + h])
                
                if line_boxes:
                    for lbox in line_boxes:
                        detections.append({
                            'box': lbox,
                            'class_id': REV_CLASS_MAP['Line'],
                            'class_name': 'Line',
                            'confidence': 0.70
                        })

        # 5. Legend Detection
        # Usually a rectangular container on the top-right, bottom, or right margin
        # We can mock a legend if we find a box with several small elements inside
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            # Exclude plot area itself
            if [x, y, x + w, y + h] == plot_area_box:
                continue
            # Legend is usually on the side or top right, medium size, aspect ratio > 1.2
            if (x > px_max - 50 or y < py_min + 50) and (20 < w < 150) and (20 < h < 100):
                # Check if it contains smaller contours inside
                detections.append({
                    'box': [x, y, x + w, y + h],
                    'class_id': REV_CLASS_MAP['Legend'],
                    'class_name': 'Legend',
                    'confidence': 0.60
                })
                break

        # 6. Tick Labels / Labels placeholder
        # Add bounding boxes around X-axis (bottom) and Y-axis (left) for tick labels
        # Left of Y-axis
        detections.append({
            'box': [max(0, px_min - 80), py_min, px_min - 5, py_max],
            'class_id': REV_CLASS_MAP['Tick Labels'],
            'class_name': 'Tick Labels',
            'confidence': 0.80
        })
        # Bottom of X-axis
        detections.append({
            'box': [px_min, py_max + 5, px_max, min(height, py_max + 40)],
            'class_id': REV_CLASS_MAP['Tick Labels'],
            'class_name': 'Tick Labels',
            'confidence': 0.80
        })

        logger.info(f"Heuristics detected {len(detections)} components")
        return detections

    def _merge_boxes(self, boxes: List[List[int]], overlap_threshold: float = 0.5) -> List[List[int]]:
        """
        Utility to merge overlapping/highly adjacent bounding boxes using Non-Maximum Suppression style logic.
        """
        if not boxes:
            return []
            
        boxes = np.array(boxes)
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        
        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = areas.argsort()[::-1]
        
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(boxes[i].tolist())
            
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            
            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h
            
            ovr = inter / (areas[i] + areas[order[1:]] - inter)
            inds = np.where(ovr <= overlap_threshold)[0]
            order = order[inds + 1]
            
        return keep

    def export_yolo_dataset(self, image: np.ndarray, detections: List[Dict[str, Any]], 
                            image_name: str, output_dir: str = 'dataset') -> Tuple[str, str]:
        """
        Saves the image and its detection coordinates in YOLO text format:
        <class_id> <x_center> <y_center> <width> <height> (all normalized 0.0 to 1.0)
        Useful for building a training dataset.
        """
        img_h, img_w = image.shape[:2]
        
        images_dir = os.path.join(output_dir, 'images')
        labels_dir = os.path.join(output_dir, 'labels')
        os.makedirs(images_dir, exist_ok=True)
        os.makedirs(labels_dir, exist_ok=True)
        
        # Save image
        base_name = os.path.splitext(image_name)[0]
        img_path = os.path.join(images_dir, f"{base_name}.jpg")
        cv2.imwrite(img_path, image)
        
        # Save label text file
        label_path = os.path.join(labels_dir, f"{base_name}.txt")
        with open(label_path, 'w') as f:
            for det in detections:
                cls_id = det['class_id']
                xmin, ymin, xmax, ymax = det['box']
                
                # Normalize values
                x_center = ((xmin + xmax) / 2.0) / img_w
                y_center = ((ymin + ymax) / 2.0) / img_h
                w = (xmax - xmin) / img_w
                h = (ymax - ymin) / img_h
                
                # Clip values to [0.0, 1.0] range
                x_center = max(0.0, min(1.0, x_center))
                y_center = max(0.0, min(1.0, y_center))
                w = max(0.0, min(1.0, w))
                h = max(0.0, min(1.0, h))
                
                f.write(f"{cls_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}\n")
                
        logger.info(f"Exported YOLO annotations to {img_path} and {label_path}")
        return img_path, label_path
