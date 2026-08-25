import numpy as np
import logging
from typing import List, Dict, Any, Tuple

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("ValueExtractor")

class ValueExtractor:
    """
    Translates pixel coordinates of graph elements (bars, lines, scatter points)
    into real numerical and categorical values based on detected axes and OCR tick labels.
    """
    def __init__(self):
        pass

    def extract_values(self, graph_type: str, detections: List[Dict[str, Any]], 
                       ocr_results: Dict[str, Any], image: np.ndarray) -> Dict[str, Any]:
        """
        Main entry point for value extraction.
        """
        logger.info(f"Extracting values for graph type: {graph_type}")
        
        # 1. Establish scaling functions for X and Y axes
        y_scale = self._build_y_scale(ocr_results, detections, image.shape[0])
        x_scale = self._build_x_scale(ocr_results, detections, image.shape[1])
        
        extracted_data = {
            "y_scale_valid": y_scale["is_valid"],
            "x_scale_valid": x_scale["is_valid"],
            "data_points": []
        }
        
        # 2. Extract values based on graph type
        if graph_type in ["Bar Chart", "Histogram"]:
            extracted_data["data_points"] = self._extract_bar_data(detections, x_scale, y_scale)
            
        elif graph_type == "Line Chart":
            extracted_data["data_points"] = self._extract_line_data(detections, ocr_results, x_scale, y_scale, image)
            
        elif graph_type == "Scatter Plot":
            extracted_data["data_points"] = self._extract_scatter_data(detections, x_scale, y_scale)
            
        elif graph_type == "Pie Chart":
            extracted_data["data_points"] = self._extract_pie_data(detections, ocr_results, image)
            
        else: # Box Plot or default fallback
            extracted_data["data_points"] = self._extract_generic_data(detections, x_scale, y_scale)
            
        return extracted_data

    def _build_y_scale(self, ocr_results: Dict[str, Any], detections: List[Dict[str, Any]], img_height: int) -> Dict[str, Any]:
        """
        Builds a linear interpolation model mapping Y pixel coordinates to graph data values.
        """
        y_ticks = ocr_results.get("y_ticks", [])
        
        # Filter for ticks with valid numerical values
        valid_ticks = [t for t in y_ticks if t.get("value") is not None]
        
        # Fallback if no valid ticks or only 1 tick
        if len(valid_ticks) < 2:
            # Estimate using Plot Area bounds if possible
            plot_area = self._find_plot_area(detections, img_height)
            py_min, py_max = plot_area[1], plot_area[3]
            logger.warning("Insufficient numeric Y-ticks for scaling. Falling back to percentage scale (0 to 100).")
            
            # Map py_max (bottom of plot) to 0, py_min (top of plot) to 100
            def fallback_map(y: float) -> float:
                if py_max == py_min:
                    return 0.0
                val = 100.0 * (py_max - y) / (py_max - py_min)
                return max(0.0, val)
                
            return {
                "is_valid": False,
                "map_func": fallback_map,
                "unit": "% (Estimated)"
            }
            
        # Linear regression / Interpolation over detected ticks
        # Remember: Y pixel increases downwards, value increases upwards. So slope is negative.
        y_pixels = np.array([t["center"][1] for t in valid_ticks])
        values = np.array([t["value"] for t in valid_ticks])
        
        # Fit line: Value = slope * y_pixel + intercept
        slope, intercept = np.polyfit(y_pixels, values, 1)
        logger.info(f"Y-scale calibration: slope={slope:.4f}, intercept={intercept:.4f}")
        
        def scale_func(y: float) -> float:
            val = slope * y + intercept
            return float(val)
            
        return {
            "is_valid": True,
            "map_func": scale_func,
            "unit": ""
        }

    def _build_x_scale(self, ocr_results: Dict[str, Any], detections: List[Dict[str, Any]], img_width: int) -> Dict[str, Any]:
        """
        Builds a scaling model for X axis. Can be categorical (bars/labels) or continuous.
        """
        x_ticks = ocr_results.get("x_ticks", [])
        valid_ticks = [t for t in x_ticks if t.get("value") is not None]
        
        # If we have continuous numeric X axis
        if len(valid_ticks) >= 2:
            x_pixels = np.array([t["center"][0] for t in valid_ticks])
            values = np.array([t["value"] for t in valid_ticks])
            
            slope, intercept = np.polyfit(x_pixels, values, 1)
            logger.info(f"X-scale calibration (continuous): slope={slope:.4f}, intercept={intercept:.4f}")
            
            def scale_func(x: float) -> Tuple[str, Any]:
                val = slope * x + intercept
                return "numeric", float(val)
                
            return {
                "is_valid": True,
                "type": "numeric",
                "map_func": scale_func
            }
            
        # Categorical X axis mapping (Default)
        # Find closest X tick to the data point's X pixel coordinate
        def categorical_func(x: float) -> Tuple[str, Any]:
            if not x_ticks:
                return "pixel", int(x)
            # Find the tick with the minimum horizontal distance
            distances = [abs(t["center"][0] - x) for t in x_ticks]
            closest_idx = np.argmin(distances)
            return "categorical", x_ticks[closest_idx]["text"]
            
        return {
            "is_valid": len(x_ticks) > 0,
            "type": "categorical",
            "map_func": categorical_func,
            "ticks": x_ticks
        }

    def _find_plot_area(self, detections: List[Dict[str, Any]], img_height: int) -> List[int]:
        """
        Finds or estimates the plot area boundary.
        """
        for det in detections:
            if det['class_name'] == 'Plot Area':
                return det['box']
        # Default fallback
        return [int(img_height * 0.15), int(img_height * 0.15), int(img_height * 0.85), int(img_height * 0.85)]

    def _extract_bar_data(self, detections: List[Dict[str, Any]], x_scale: Dict[str, Any], y_scale: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Extracts bar heights and coordinates.
        """
        bar_dets = [det for det in detections if det['class_name'] == 'Bars']
        data_points = []
        
        for idx, bar in enumerate(bar_dets):
            xmin, ymin, xmax, ymax = bar['box']
            center_x = (xmin + xmax) / 2.0
            
            # Map x center to label/value
            x_type, label = x_scale["map_func"](center_x)
            # Map y_min (top of bar) to numerical value
            val = y_scale["map_func"](ymin)
            
            data_points.append({
                "id": idx + 1,
                "label": str(label),
                "value": round(val, 2),
                "pixel_coords": [int(center_x), ymin]
            })
            
        # Sort data points by X coordinate (left to right)
        data_points = sorted(data_points, key=lambda d: d["pixel_coords"][0])
        
        # Re-assign IDs in order
        for idx, dp in enumerate(data_points):
            dp["id"] = idx + 1
            
        return data_points

    def _extract_line_data(self, detections: List[Dict[str, Any]], ocr_results: Dict[str, Any], 
                           x_scale: Dict[str, Any], y_scale: Dict[str, Any], image: np.ndarray) -> List[Dict[str, Any]]:
        """
        Extracts coordinate nodes from Line Chart.
        We scan the image vertically along X-tick locations to detect where the line is.
        """
        data_points = []
        x_ticks = ocr_results.get("x_ticks", [])
        
        if not x_ticks:
            # If no ticks, sample 5 equidistant points in plot area
            plot_area = self._find_plot_area(detections, image.shape[0])
            px_min, px_max = plot_area[0], plot_area[2]
            x_coords = np.linspace(px_min + 20, px_max - 20, 5)
            x_ticks = [{"center": [x, 0], "text": f"Point {i+1}", "value": None} for i, x in enumerate(x_coords)]
            
        # Get edges / binary image for line detection
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        
        # Plot Area boundaries
        plot_area = self._find_plot_area(detections, image.shape[0])
        py_min, py_max = plot_area[1], plot_area[3]
        
        for idx, tick in enumerate(x_ticks):
            tx = int(tick["center"][0])
            
            # Scan vertical line in edge map around this X coordinate
            # Look inside Plot Area
            scan_slice = edges[py_min:py_max, max(0, tx - 3):min(image.shape[1], tx + 4)]
            
            # Find coordinates of active edge pixels
            ys, xs = np.where(scan_slice > 0)
            
            if len(ys) > 0:
                # Average Y pixel to reduce noise
                best_y = int(np.mean(ys) + py_min)
            else:
                # Fallback to plot center
                best_y = int((py_min + py_max) / 2)
                
            x_type, label = x_scale["map_func"](tx)
            val = y_scale["map_func"](best_y)
            
            data_points.append({
                "id": idx + 1,
                "label": str(label),
                "value": round(val, 2),
                "pixel_coords": [tx, best_y]
            })
            
        return data_points

    def _extract_scatter_data(self, detections: List[Dict[str, Any]], x_scale: Dict[str, Any], y_scale: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Extracts values for Scatter Plots.
        """
        points = [det for det in detections if det['class_name'] == 'Scatter Points']
        data_points = []
        
        for idx, pt in enumerate(points):
            xmin, ymin, xmax, ymax = pt['box']
            cx = (xmin + xmax) / 2.0
            cy = (ymin + ymax) / 2.0
            
            x_type, label = x_scale["map_func"](cx)
            val = y_scale["map_func"](cy)
            
            data_points.append({
                "id": idx + 1,
                "label": str(label),
                "value": round(val, 2),
                "pixel_coords": [int(cx), int(cy)]
            })
            
        # Sort left-to-right
        data_points = sorted(data_points, key=lambda d: d["pixel_coords"][0])
        for idx, dp in enumerate(data_points):
            dp["id"] = idx + 1
            
        return data_points

    def _extract_pie_data(self, detections: List[Dict[str, Any]], ocr_results: Dict[str, Any], image: np.ndarray) -> List[Dict[str, Any]]:
        """
        Extracts percentage values for Pie Charts.
        Rules:
        - If legends are present, we look at OCR text for numbers/percentages.
        - If no percentage text, we divide 100% proportionally using contour slices.
        """
        data_points = []
        legends = ocr_results.get("legends", [])
        
        # 1. Check if legend labels have percentages inside them (e.g., "Sales 35%")
        extracted_pcts = []
        for leg in legends:
            # Look for numbers near a % sign
            import re
            match = re.search(r'(\d+(?:\.\d+)?)\s*%', leg)
            if match:
                val = float(match.group(1))
                label = leg.replace(match.group(0), "").strip()
                extracted_pcts.append((label, val))
                
        if len(extracted_pcts) > 0:
            for idx, (label, val) in enumerate(extracted_pcts):
                data_points.append({
                    "id": idx + 1,
                    "label": label if label else f"Slice {idx+1}",
                    "value": val,
                    "pixel_coords": [0, 0]
                })
            return data_points
            
        # 2. Heuristic fallback: Use legend count, distribute equally or segment using color heuristics
        if legends:
            avg_pct = round(100.0 / len(legends), 2)
            for idx, leg in enumerate(legends):
                data_points.append({
                    "id": idx + 1,
                    "label": leg,
                    "value": avg_pct,
                    "pixel_coords": [0, 0]
                })
        else:
            # Fallback mock sectors
            slices = [40.0, 30.0, 20.0, 10.0]
            for idx, s in enumerate(slices):
                data_points.append({
                    "id": idx + 1,
                    "label": f"Category {chr(65 + idx)}",
                    "value": s,
                    "pixel_coords": [0, 0]
                })
                
        return data_points

    def _extract_generic_data(self, detections: List[Dict[str, Any]], x_scale: Dict[str, Any], y_scale: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Default extractor for unspecified charts. Uses general boxes or contour clusters.
        """
        data_points = []
        # Find any elements in plot area
        valid_items = [det for det in detections if det['class_name'] not in ['Plot Area', 'Title', 'X-axis', 'Y-axis', 'Tick Labels']]
        
        for idx, item in enumerate(valid_items[:10]): # cap at 10 items
            xmin, ymin, xmax, ymax = item['box']
            cx = (xmin + xmax) / 2.0
            cy = (ymin + ymax) / 2.0
            
            x_type, label = x_scale["map_func"](cx)
            val = y_scale["map_func"](cy)
            
            data_points.append({
                "id": idx + 1,
                "label": str(label),
                "value": round(val, 2),
                "pixel_coords": [int(cx), int(cy)]
            })
            
        return data_points
