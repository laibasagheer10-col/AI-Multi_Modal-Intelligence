"""
scripts/generate_chart_extraction_report.py
============================================
Generates reports/chart_analysis/chart_extraction_examples.csv

Runs ChartDataExtractor against a sample of test-split images from the
ChartGalaxy dataset and records extraction results.

Usage:
    python -m scripts.generate_chart_extraction_report

Requirements:
    • ChartDataExtractor (EasyOCR) available
    • data/chart_galaxy/test/ populated
    • Do NOT require internet / Ollama / GPU

Limitations are documented honestly in the output report.
"""

import sys
import csv
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

DATA_DIR    = BASE_DIR / "data" / "chart_galaxy" / "test"
REPORT_DIR  = BASE_DIR / "reports" / "chart_analysis"
REPORT_PATH = REPORT_DIR / "chart_extraction_examples.csv"

SELECTED_CLASSES = [
    "alluvial_diagram_plain_chart_01",
    "alluvial_diagram_01_dark",
    "bump_chart_09",
    "bump_chart_13",
    "horizontal_group_bar_chart_03",
]

# Limit images per class so the report runs in a reasonable time
MAX_PER_CLASS = 2


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading ChartDataExtractor (EasyOCR) …")
    from src.computer_vision.chart_analysis.extractor import ChartDataExtractor
    extractor = ChartDataExtractor()
    print("Extractor ready.\n")

    rows = []
    for cls in SELECTED_CLASSES:
        cls_dir = DATA_DIR / cls
        if not cls_dir.exists():
            print(f"  [SKIP] {cls} — directory not found.")
            continue

        images = sorted(cls_dir.glob("*.png"))[:MAX_PER_CLASS]
        images += sorted(cls_dir.glob("*.jpg"))[:MAX_PER_CLASS]
        images = images[:MAX_PER_CLASS]

        for img_path in images:
            print(f"  Processing {img_path.name} [{cls}] …", end=" ")
            try:
                result = extractor.extract(img_path, cls)
            except Exception as exc:
                print(f"ERROR — {exc}")
                rows.append({
                    "image":               img_path.name,
                    "chart_type":          cls,
                    "extracted_title":     "ERROR",
                    "categories":          "ERROR",
                    "values":              "ERROR",
                    "maximum":             "N/A",
                    "minimum":             "N/A",
                    "mean":                "N/A",
                    "extraction_confidence": 0.0,
                })
                continue

            stats = result.get("statistics") or {}
            categories = result.get("categories") or []
            values     = result.get("values")

            row = {
                "image":               img_path.name,
                "chart_type":          cls,
                "extracted_title":     result.get("title") or "",
                "categories":          "; ".join(str(c) for c in categories) if categories else "UNAVAILABLE",
                "values":              "; ".join(str(v) for v in values) if values else "UNAVAILABLE",
                "maximum":             f"{stats['maximum']['category']} = {stats['maximum']['value']}" if stats.get("maximum") else "UNAVAILABLE",
                "minimum":             f"{stats['minimum']['category']} = {stats['minimum']['value']}" if stats.get("minimum") else "UNAVAILABLE",
                "mean":                str(stats.get("mean", "UNAVAILABLE")),
                "extraction_confidence": f"{result.get('extraction_confidence', 0.0):.4f}",
            }
            rows.append(row)
            print(
                f"done — conf={result.get('extraction_confidence', 0):.1%}, "
                f"cats={len(categories)}, "
                f"vals={'yes' if values else 'no'}"
            )

    fieldnames = ["image", "chart_type", "extracted_title", "categories",
                  "values", "maximum", "minimum", "mean", "extraction_confidence"]

    with open(REPORT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nReport written to {REPORT_PATH}")
    print(f"Total rows: {len(rows)}")


if __name__ == "__main__":
    main()
