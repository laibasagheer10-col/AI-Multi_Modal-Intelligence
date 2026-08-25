import numpy as np
import logging
from typing import List, Dict, Any, Tuple

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("RuleEngine")

class RuleEngine:
    """
    Classifies the graph type based on object detections and contour analysis
    using rule-based decision trees.
    """
    def __init__(self):
        pass

    def classify_graph_type(self, preprocessed_data: Dict[str, Any], ocr_results: Dict[str, Any] = None, 
                            detections: List[Dict[str, Any]] = None, use_yolo: bool = False) -> Dict[str, Any]:
        """
        Classifies the chart type using a simple deterministic rule set driven by
        the detected component classes and the image geometry.
        """
        reasoning = []
        if not detections:
            detections = []

        class_names = [det['class_name'] for det in detections]
        counts = self._count_detections(detections)
        contours = preprocessed_data.get('contours', []) if preprocessed_data else []

        # 1. Strong detections first
        if counts.get('Bars', 0) >= 3:
            bar_boxes = [det['box'] for det in detections if det['class_name'] == 'Bars']
            is_adjacent, spacing_info = self._check_adjacent_bars(bar_boxes)
            if is_adjacent:
                graph_type = 'Histogram'
                reasoning.append(f"Detected multiple adjacent bars ({spacing_info}).")
                confidence = 0.86
            else:
                graph_type = 'Bar Chart'
                reasoning.append(f"Detected spaced vertical bars ({spacing_info}).")
                confidence = 0.84
            logger.info(f"Graph classified as '{graph_type}' with confidence {confidence:.2f}")
            return {'graph_type': graph_type, 'confidence': round(confidence, 2), 'reasoning': reasoning}

        if counts.get('Scatter Points', 0) >= 3:
            graph_type = 'Scatter Plot'
            reasoning.append("Detected multiple isolated scatter markers.")
            confidence = 0.83
            logger.info(f"Graph classified as '{graph_type}' with confidence {confidence:.2f}")
            return {'graph_type': graph_type, 'confidence': round(confidence, 2), 'reasoning': reasoning}

        if counts.get('Line', 0) >= 1 or 'Line' in class_names:
            graph_type = 'Line Chart'
            reasoning.append("Detected a line-like component inside the plot area.")
            confidence = 0.80
            logger.info(f"Graph classified as '{graph_type}' with confidence {confidence:.2f}")
            return {'graph_type': graph_type, 'confidence': round(confidence, 2), 'reasoning': reasoning}

        # 2. Geometry-based recognition from contours
        import cv2
        img_h, img_w = preprocessed_data['resized'].shape[:2] if preprocessed_data and preprocessed_data.get('resized') is not None else (1, 1)
        img_area = img_w * img_h
        pie_like = False
        rect_count = 0
        box_like_count = 0
        vertical_lines = 0
        bar_like_count = 0
        scatter_like_count = 0
        strong_line_count = 0

        for c in contours:
            area = cv2.contourArea(c)
            if area < 15:
                continue
            perimeter = cv2.arcLength(c, True)
            if perimeter == 0:
                continue
            x, y, w, h = cv2.boundingRect(c)
            aspect_ratio = h / w if w > 0 else 0
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            approx = cv2.approxPolyDP(c, 0.03 * perimeter, True)
            center_x = x + (w / 2)
            center_y = y + (h / 2)

            if area > 0.02 * img_area and area < 0.55 * img_area and 0.75 < aspect_ratio < 1.25 and circularity > 0.72:
                if 0.25 * img_w < center_x < 0.75 * img_w and 0.25 * img_h < center_y < 0.75 * img_h:
                    pie_like = True

            if 15 < w < 90 and 20 < h < 140 and 0.8 < aspect_ratio < 2.0 and area > 50:
                box_like_count += 1

            if 2 < w < 24 and 2 < h < 24 and 0.65 < aspect_ratio < 1.35 and area < 0.01 * img_area and circularity > 0.40:
                scatter_like_count += 1

            if w < 8 and h > 35 and 0.1 * img_w < x < 0.9 * img_w:
                vertical_lines += 1

            if len(approx) == 4 and aspect_ratio > 1.2 and 10 < w < 0.35 * img_w and 20 < h < 0.85 * img_h and area > 40:
                rect_count += 1
                if y + h > 0.7 * img_h:
                    bar_like_count += 1

            if (w > 0.25 * img_w and h < 0.06 * img_h) or (w > 0.15 * img_w and h < 0.02 * img_h):
                strong_line_count += 1

        if pie_like:
            graph_type = 'Pie Chart'
            reasoning.append("Contour geometry matches a large circular pie structure.")
            confidence = 0.82
        elif vertical_lines >= 2 and box_like_count >= 1:
            graph_type = 'Box Plot'
            reasoning.append("Contour geometry matches box-and-whisker structures.")
            confidence = 0.80
        elif bar_like_count >= 3 or rect_count >= 4:
            graph_type = 'Histogram' if bar_like_count >= 4 or rect_count >= 6 else 'Bar Chart'
            reasoning.append("Contour analysis found bar-like rectangles.")
            confidence = 0.74
        elif scatter_like_count >= 3:
            graph_type = 'Scatter Plot'
            reasoning.append("Contour analysis found multiple small circular markers.")
            confidence = 0.80
        elif self._looks_like_line_chart(preprocessed_data) or strong_line_count >= 2:
            graph_type = 'Line Chart'
            reasoning.append("Edge analysis found a line-like structure in the plot area.")
            confidence = 0.80
        else:
            # 3. OCR keywords as a weak fallback
            title_lower = (ocr_results or {}).get('title', '').lower()
            x_label_lower = (ocr_results or {}).get('x_axis_label', '').lower()
            y_label_lower = (ocr_results or {}).get('y_axis_label', '').lower()
            legends = (ocr_results or {}).get('legends', [])
            y_ticks = (ocr_results or {}).get('y_ticks', [])
            x_ticks = (ocr_results or {}).get('x_ticks', [])

            if any(k in title_lower or k in x_label_lower or k in y_label_lower for k in ['share', 'market share', 'percentage', 'distribution']):
                graph_type = 'Pie Chart'
                reasoning.append("OCR text suggests share or percentage composition.")
                confidence = 0.82
            elif any(k in title_lower for k in ['box', 'whisker']):
                graph_type = 'Box Plot'
                reasoning.append("OCR text suggests a box plot.")
                confidence = 0.80
            elif 'distribution' in title_lower or 'frequency' in y_label_lower or 'count' in y_label_lower:
                graph_type = 'Histogram'
                reasoning.append("OCR text suggests a distribution or frequency plot.")
                confidence = 0.78
            elif 'correlation' in title_lower or 'scatter' in title_lower:
                graph_type = 'Scatter Plot'
                reasoning.append("OCR text suggests a scatter plot.")
                confidence = 0.78
            elif len(legends) >= 2 and len(y_ticks) == 0:
                graph_type = 'Pie Chart'
                reasoning.append("Legend labels without numeric Y ticks suggest a pie chart.")
                confidence = 0.78
            else:
                graph_type = 'Scatter Plot'
                reasoning.append("No strong chart signal found; defaulting to scatter plot.")
                confidence = 0.59

        logger.info(f"Graph classified as '{graph_type}' with confidence {confidence:.2f}")
        return {'graph_type': graph_type, 'confidence': round(confidence, 2), 'reasoning': reasoning}

    def _looks_like_line_chart(self, preprocessed_data: Dict[str, Any]) -> bool:
        """
        Checks whether the edge map contains a line-like structure in the plot area.
        """
        if not preprocessed_data:
            return False

        edges = preprocessed_data.get('edges')
        if edges is None:
            return False

        import cv2
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=20, minLineLength=25, maxLineGap=10)
        return lines is not None and len(lines) >= 6

    def _count_detections(self, detections: List[Dict[str, Any]]) -> Dict[str, int]:
        """
        Helper to count detections by class name.
        """
        counts = {}
        for det in detections:
            cls_name = det['class_name']
            counts[cls_name] = counts.get(cls_name, 0) + 1
        return counts

    def _check_adjacent_bars(self, bar_boxes: List[List[int]], threshold_ratio: float = 0.15) -> Tuple[bool, str]:
        """
        Checks if the detected bars are adjacent (Histogram) or spaced (Bar Chart).
        """
        if len(bar_boxes) <= 1:
            return False, "Not enough bars to check adjacency."

        # Sort bars by their X coordinate
        sorted_bars = sorted(bar_boxes, key=lambda b: b[0])
        
        gaps = []
        bar_widths = []
        
        for i in range(len(sorted_bars) - 1):
            curr_bar = sorted_bars[i]
            next_bar = sorted_bars[i+1]
            
            curr_w = curr_bar[2] - curr_bar[0]
            bar_widths.append(curr_w)
            
            gap = next_bar[0] - curr_bar[2]
            gaps.append(max(0, gap))
            
        avg_width = np.mean(bar_widths) if bar_widths else 1.0
        avg_gap = np.mean(gaps) if gaps else 0.0
        
        # If the average gap is less than 15% of the average bar width, they are adjacent
        is_adjacent = avg_gap < (avg_width * threshold_ratio)
        spacing_info = f"avg width: {avg_width:.1f}px, avg gap: {avg_gap:.1f}px"
        return is_adjacent, spacing_info

    def _check_box_plot(self, detections: List[Dict[str, Any]], preprocessed_data: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """
        Heuristic check for Box Plots (Box + Whiskers).
        """
        reasoning = []
        # Custom model label check
        box_plot_component_detected = False
        for det in detections:
            if 'box' in det['class_name'].lower() and 'plot' in det['class_name'].lower():
                box_plot_component_detected = True
                
        if box_plot_component_detected:
            reasoning.append("Detected specific Box Plot component classes.")
            return True, reasoning

        # Contour analysis helper for Box Plots
        if preprocessed_data and 'contours' in preprocessed_data:
            contours = preprocessed_data['contours']
            boxes = []
            vertical_lines = []
            
            for c in contours:
                x, y, w, h = cv2.boundingRect(c)
                # Check for standard box dimensions
                if 20 < w < 100 and 30 < h < 150:
                    boxes.append((x, y, w, h))
                # Check for vertical whisker lines
                elif w < 10 and h > 40:
                    vertical_lines.append((x, y, w, h))
            
            # If we have a central box and vertical lines going out, it's likely a box plot
            if len(boxes) >= 1 and len(vertical_lines) >= 2:
                reasoning.append(f"Geometric match: Found {len(boxes)} boxes and {len(vertical_lines)} vertical lines (whiskers).")
                return True, reasoning
                
        return False, []

    def _classify_by_contours(self, contours: list, img_shape: Tuple[int, int], reasoning: List[str]) -> Dict[str, Any]:
        """
        Contour-based classification fallback.
        """
        img_h, img_w = img_shape[:2]
        img_area = img_w * img_h
        
        rect_count = 0
        circle_count = 0
        line_count = 0
        pie_match = False
        
        for c in contours:
            import cv2
            area = cv2.contourArea(c)
            if area < 50: # filter noise
                continue
                
            perimeter = cv2.arcLength(c, True)
            if perimeter == 0:
                continue
                
            approx = cv2.approxPolyDP(c, 0.03 * perimeter, True)
            x, y, w, h = cv2.boundingRect(c)
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            aspect_ratio = h / w if w > 0 else 0

            # Pie Chart check
            if circularity > 0.80 and area > 0.15 * img_area:
                pie_match = True
                break

            # Rectangles check (potential bars)
            if len(approx) == 4 and aspect_ratio > 1.2 and w > 10:
                rect_count += 1
            # Circles check (potential scatter points)
            elif circularity > 0.75 and 5 < w < 25 and 5 < h < 25:
                circle_count += 1
            # Line check (horizontal line-like contours)
            elif w > 100 and h < 20:
                line_count += 1

        if pie_match:
            reasoning.append("Contour analysis: Found a large circle in the image center. Match -> Pie Chart.")
            return {'graph_type': 'Pie Chart', 'confidence': 0.80, 'reasoning': reasoning}
        elif rect_count > 2:
            reasoning.append(f"Contour analysis: Found {rect_count} vertical rectangular shapes. Match -> Bar Chart.")
            return {'graph_type': 'Bar Chart', 'confidence': 0.75, 'reasoning': reasoning}
        elif circle_count > 5:
            reasoning.append(f"Contour analysis: Found {circle_count} small isolated circular shapes. Match -> Scatter Plot.")
            return {'graph_type': 'Scatter Plot', 'confidence': 0.70, 'reasoning': reasoning}
        elif line_count >= 1:
            reasoning.append(f"Contour analysis: Found horizontal line-like contours. Match -> Line Chart.")
            return {'graph_type': 'Line Chart', 'confidence': 0.65, 'reasoning': reasoning}

        reasoning.append("Contour analysis inconclusive. Defaulting to Line Chart.")
        return {'graph_type': 'Line Chart', 'confidence': 0.40, 'reasoning': reasoning}
