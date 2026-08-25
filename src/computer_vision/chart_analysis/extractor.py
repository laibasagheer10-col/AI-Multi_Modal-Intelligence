"""
ChartDataExtractor — Phase 6 Step 5
====================================
Extracts structured visual information from chart images using EasyOCR and
OpenCV preprocessing. Supports chart-type-specific extraction where numerical
parsing is practical (horizontal_group_bar_chart_03). For other types, returns
detected raw text and honestly marks numerical extraction as unavailable.

Key design principles
---------------------
* Never hallucinate values. If OCR cannot confidently determine a number,
  the field is set to None / [].
* Derived statistics are only calculated from confidently extracted values.
* Chart-type-specific parsing is applied only where it is reliable.
* Image preprocessing is applied to a copy — the original is never modified.
"""

import cv2
import numpy as np
import easyocr
import re
import logging
from pathlib import Path
from typing import Optional, List, Dict, Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Display-name mapping (shared with service.py)
# ---------------------------------------------------------------------------
DISPLAY_NAMES: Dict[str, str] = {
    "alluvial_diagram_plain_chart_01": "Alluvial Diagram (Plain)",
    "alluvial_diagram_01_dark":        "Alluvial Diagram (Dark Mode)",
    "bump_chart_09":                   "Bump Chart (Variation 9)",
    "bump_chart_13":                   "Bump Chart (Variation 13)",
    "horizontal_group_bar_chart_03":   "Horizontal Group Bar Chart",
    "uncertain":                       "Uncertain Chart Type",
}

# ---------------------------------------------------------------------------
# Chart types where numerical extraction is attempted
# ---------------------------------------------------------------------------
NUMERICALLY_EXTRACTABLE = {"horizontal_group_bar_chart_03"}

# ---------------------------------------------------------------------------
# Minimum image width for reliable OCR (images narrower than this are upscaled)
# ---------------------------------------------------------------------------
MIN_OCR_WIDTH = 800


class ChartDataExtractor:
    """
    Extracts structured chart data (title, axis labels, categories, values,
    statistics) from a chart image using EasyOCR and OpenCV.

    Usage
    -----
    >>> extractor = ChartDataExtractor()
    >>> result = extractor.extract(image, chart_type)

    ``image`` may be a file path (str / Path) or a numpy array (BGR, as
    returned by ``cv2.imread``).

    Returns
    -------
    dict with keys:
        title                 : str | None
        x_axis_label          : str | None
        y_axis_label          : str | None
        categories            : list[str]
        values                : list[float] | None
        percentages           : list[float]
        legend                : list[str]
        raw_text              : list[str]
        extraction_confidence : float   (0.0 – 1.0)
        statistics            : dict | None
    """

    def __init__(self):
        import torch
        gpu = torch.cuda.is_available()
        self.reader = easyocr.Reader(["en"], gpu=gpu)
        logger.info("ChartDataExtractor: EasyOCR reader initialised (GPU=%s).", gpu)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(self, image, chart_type: str) -> Dict[str, Any]:
        """
        Main entry point.  Load the image, run OCR on a preprocessed copy,
        then dispatch to chart-type-specific parsing.
        """
        img = self._load_image(image)
        if img is None:
            raise ValueError("Failed to load image for extraction.")

        # Work on a pre-processed copy; original img is untouched.
        proc = self._preprocess(img)

        detections = self._run_ocr(proc)
        raw_text = [d["text"] for d in detections]
        confidences = [d["confidence"] for d in detections]
        avg_conf = float(np.mean(confidences)) if confidences else 0.0

        h, w = proc.shape[:2]

        # ---- Title -------------------------------------------------------
        title = self._detect_title(detections, h, w)

        # ---- Axis labels (regional heuristics) ---------------------------
        x_axis_label = self._detect_x_axis_label(detections, h, w, title)
        y_axis_label = self._detect_y_axis_label(detections, h, w, title)

        # ---- Initialise output dict --------------------------------------
        data: Dict[str, Any] = {
            "title":                title,
            "x_axis_label":         x_axis_label,
            "y_axis_label":         y_axis_label,
            "categories":           [],
            "values":               None,
            "percentages":          [],
            "legend":               [],
            "warnings":             [],
            "raw_text":             raw_text,
            "extraction_confidence": round(avg_conf, 4),
            "statistics":           None,
        }

        # 1. OCR Confidence check
        if detections and avg_conf < 0.80:
            data["warnings"].append(f"Low average OCR text confidence ({avg_conf:.1%}). Some labels or numbers may be misread.")

        # ---- Chart-type-specific extraction ------------------------------
        if chart_type in NUMERICALLY_EXTRACTABLE:
            self._extract_bar_chart(data, detections, h, w, title)
        else:
            # For alluvial / bump charts: extract text context, no numeric parse
            self._extract_text_only(data, detections, h, w, title)

        return data

    # ------------------------------------------------------------------
    # Pre-processing
    # ------------------------------------------------------------------

    def _load_image(self, image) -> Optional[np.ndarray]:
        """Accept file path (str/Path) or BGR numpy array."""
        if isinstance(image, (str, Path)):
            img = cv2.imread(str(image))
        elif isinstance(image, np.ndarray):
            img = image.copy()
        else:
            raise TypeError("Image must be a filepath (str/Path) or numpy array.")
        return img

    def _preprocess(self, img: np.ndarray) -> np.ndarray:
        """
        Convert to grayscale, upscale if small, apply CLAHE for contrast
        enhancement.  Returns a single-channel uint8 array ready for OCR.

        The caller's `img` is never modified.
        """
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Upscale narrow images so OCR can read small text
        if w < MIN_OCR_WIDTH:
            scale = MIN_OCR_WIDTH / w
            new_h = int(h * scale)
            gray = cv2.resize(gray, (MIN_OCR_WIDTH, new_h), interpolation=cv2.INTER_CUBIC)

        # CLAHE contrast enhancement (helps with low-contrast chart labels)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

        return gray

    # ------------------------------------------------------------------
    # OCR
    # ------------------------------------------------------------------

    def _run_ocr(self, proc: np.ndarray) -> List[Dict[str, Any]]:
        """Run EasyOCR and return a list of detection dicts."""
        try:
            results = self.reader.readtext(proc)
        except Exception as exc:
            logger.warning("OCR failed: %s", exc)
            return []

        h, w = proc.shape[:2]
        detections = []
        for bbox, text, conf in results:
            text = text.strip()
            if not text:
                continue
            xs = [p[0] for p in bbox]
            ys = [p[1] for p in bbox]
            box = [min(xs), min(ys), max(xs), max(ys)]
            center = [(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0]
            # Normalise center to [0, 1] for layout-agnostic heuristics
            rel_cx = center[0] / w
            rel_cy = center[1] / h
            detections.append({
                "text":       text,
                "confidence": float(conf),
                "box":        box,
                "center":     center,
                "rel_cx":     rel_cx,
                "rel_cy":     rel_cy,
            })
        return detections

    # ------------------------------------------------------------------
    # Layout heuristics — Title / Axes
    # ------------------------------------------------------------------

    def _detect_title(
        self, detections: List[Dict], h: float, w: float
    ) -> Optional[str]:
        """
        Heuristic: the title is the longest meaningful text in the top 20 %
        of the image that is not a pure number.
        """
        candidates = [
            d for d in detections
            if d["rel_cy"] < 0.20
            and len(d["text"]) > 2
            and not d["text"].replace(".", "", 1).lstrip("-").isdigit()
        ]
        if not candidates:
            return None
        # Sort top-to-bottom, then left-to-right; take the top row
        candidates.sort(key=lambda d: (d["rel_cy"], d["rel_cx"]))
        # Group detections that are on approximately the same y-row
        row_threshold = 0.04  # within 4 % of image height
        top_y = candidates[0]["rel_cy"]
        top_row = [d for d in candidates if abs(d["rel_cy"] - top_y) < row_threshold]
        top_row.sort(key=lambda d: d["rel_cx"])
        words = [d["text"] for d in top_row[:6]]
        return " ".join(words) if words else None

    def _detect_x_axis_label(
        self,
        detections: List[Dict],
        h: float,
        w: float,
        title: Optional[str],
    ) -> Optional[str]:
        """
        X-axis label: non-numeric text in the bottom 15 % of the image,
        roughly centred horizontally (rel_cx between 0.25 and 0.75).
        """
        candidates = [
            d for d in detections
            if d["rel_cy"] > 0.85
            and 0.20 < d["rel_cx"] < 0.80
            and len(d["text"]) > 2
            and not d["text"].replace(".", "", 1).lstrip("-").isdigit()
            and d["text"] != (title or "")
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda d: d["rel_cy"], reverse=True)
        return candidates[0]["text"]

    def _detect_y_axis_label(
        self,
        detections: List[Dict],
        h: float,
        w: float,
        title: Optional[str],
    ) -> Optional[str]:
        """
        Y-axis label: non-numeric text in the left 15 % of the image,
        vertically centred (rel_cy between 0.25 and 0.75).
        """
        candidates = [
            d for d in detections
            if d["rel_cx"] < 0.15
            and 0.20 < d["rel_cy"] < 0.80
            and len(d["text"]) > 2
            and not d["text"].replace(".", "", 1).lstrip("-").isdigit()
            and d["text"] != (title or "")
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda d: abs(d["rel_cy"] - 0.5))
        return candidates[0]["text"]

    # ------------------------------------------------------------------
    # Chart-type-specific extraction
    # ------------------------------------------------------------------

    def _extract_bar_chart(
        self,
        data: Dict[str, Any],
        detections: List[Dict],
        h: float,
        w: float,
        title: Optional[str],
    ) -> None:
        """
        horizontal_group_bar_chart_03 — attempt category→value pairing.

        Strategy
        --------
        * Left-aligned non-numeric text (rel_cx < 0.45) → category labels.
        * Numeric detections that are NOT year-like → data values.
        * Right-aligned non-numeric text (rel_cx > 0.70) → legend entries.
        * Year-like numbers (1850 – 2100) are treated as category labels.
        * If we cannot pair categories with values, values is set to None
          (no hallucination).
        """
        title_text = title or ""
        numbers: List[float] = []
        categories: List[str] = []
        legends: List[str] = []

        title_words = set(title_text.lower().split()) if title_text else set()

        for d in detections:
            txt = d["text"]
            num = self._clean_numeric(txt)

            if num is not None:
                if 1850 <= num <= 2100:
                    # Treat year-like numbers as category labels
                    categories.append(str(int(num)))
                else:
                    numbers.append(num)
            else:
                # Non-numeric — only exclude if the text IS the full title
                is_title = (txt == title_text)
                # Non-numeric
                if (
                    d["rel_cx"] < 0.45
                    and len(txt) > 2
                    and not is_title
                    and not self._is_axis_region(d)
                ):
                    categories.append(txt)
                elif (
                    d["rel_cx"] > 0.70
                    and len(txt) > 2
                    and not is_title
                ):
                    legends.append(txt)

        # De-duplicate while preserving order
        categories = list(dict.fromkeys(categories))
        numbers = list(dict.fromkeys(numbers))
        data["legend"] = list(dict.fromkeys(legends))

        # Warning Heuristics: Category/Value Length Mismatch
        if len(categories) != len(numbers):
            data["warnings"].append(
                f"Category count ({len(categories)}) and value count ({len(numbers)}) mismatch before truncation. "
                "Some values may be misaligned or offset."
            )

        # Warning Heuristics: Geographic / Legend Metadata leak
        meta_keywords = {"new york", "ny", "los angeles", "ca", "chicago", "il", "london", "uk", "usa", "germany", "berlin", "manchester"}
        leaked_meta = [c for c in categories if c.lower() in meta_keywords]
        if leaked_meta:
            data["warnings"].append(
                f"Potential OCR metadata leak detected in categories: {', '.join(leaked_meta)}. "
                "Unrelated legend or axis labels may be mixed into the category data."
            )

        if categories and numbers:
            n = min(len(categories), len(numbers))
            cats = categories[:n]
            vals = numbers[:n]

            data["categories"] = cats
            data["values"] = vals
            data["statistics"] = self._compute_statistics(cats, vals)
        else:
            # Provide what we have; do NOT invent missing values
            data["categories"] = categories
            data["values"] = None  # explicitly unavailable

    def _extract_text_only(
        self,
        data: Dict[str, Any],
        detections: List[Dict],
        h: float,
        w: float,
        title: Optional[str],
    ) -> None:
        """
        For chart types where numerical extraction is unreliable
        (alluvial diagrams, bump charts).  Extract legend/series names
        from OCR and mark numerical data as unavailable.
        """
        title_text = title or ""
        legends: List[str] = []

        for d in detections:
            txt = d["text"]
            is_title = (txt == title_text)
            if (
                len(txt) > 2
                and not is_title
                and not self._clean_numeric(txt)
                and not self._is_axis_region(d)
            ):
                # Right-side or top-right detections are typically legend labels
                if d["rel_cx"] > 0.55:
                    legends.append(txt)

        data["legend"] = list(dict.fromkeys(legends))
        data["categories"] = []
        data["values"] = None  # Numerical extraction not available for this type

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_statistics(
        categories: List[str], values: List[float]
    ) -> Dict[str, Any]:
        """
        Compute descriptive statistics from confidently extracted numeric data.
        Returns a dict or None if values are empty.
        """
        if not values:
            return None

        arr = np.array(values, dtype=float)
        max_idx = int(np.argmax(arr))
        min_idx = int(np.argmin(arr))

        return {
            "maximum": {
                "category": categories[max_idx],
                "value":    float(arr[max_idx]),
            },
            "minimum": {
                "category": categories[min_idx],
                "value":    float(arr[min_idx]),
            },
            "mean":   round(float(np.mean(arr)),   4),
            "median": round(float(np.median(arr)), 4),
            "total":  round(float(np.sum(arr)),    4),
            "range":  round(float(np.ptp(arr)),    4),
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _clean_numeric(text: str) -> Optional[float]:
        """
        Parse a numeric string, supporting k/M suffixes and % signs.
        Returns None if the text cannot be reliably parsed as a number.
        """
        stripped = text.strip()
        # Handle percentage
        is_pct = stripped.endswith("%")
        if is_pct:
            stripped = stripped[:-1]

        # Remove currency, commas, spaces
        cleaned = re.sub(r"[^\d.\-eE]", "", stripped)

        if not cleaned or cleaned in (".", "-", "e", "E"):
            return None

        # Reject strings that have more than one decimal point
        if cleaned.count(".") > 1:
            return None

        try:
            val = float(cleaned)
        except ValueError:
            return None

        # Apply multiplier suffixes present in original text
        lower = text.lower()
        if "k" in lower:
            val *= 1_000
        elif "m" in lower and not lower.startswith("m"):
            val *= 1_000_000

        return val

    @staticmethod
    def _is_axis_region(d: Dict) -> bool:
        """
        Heuristic: detections in the very bottom strip or very top strip
        of the image are likely axis tick labels / title, not categories.
        """
        return d["rel_cy"] > 0.88 or d["rel_cy"] < 0.12
