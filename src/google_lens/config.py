"""
Configuration settings for the Google Lens / Reverse Image Search module.
Maintains absolute paths to the underlying Google_Lens_AI_Project artifacts and scripts.
"""

from pathlib import Path

# Base Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
GOOGLE_LENS_DIR = PROJECT_ROOT / "Google_Lens_AI_Project" / "Google_Lens_AI_Project"
GOOGLE_LENS_SRC_DIR = GOOGLE_LENS_DIR / "src"
GOOGLE_LENS_DATA_DIR = GOOGLE_LENS_DIR / "data"

# Input & Results Directories
INPUT_DIR = GOOGLE_LENS_DATA_DIR / "input_images"
RESULTS_DIR = GOOGLE_LENS_DATA_DIR / "results"
GOOGLE_LENS_RESULTS_DIR = RESULTS_DIR
FINAL_DIR = RESULTS_DIR / "final"
VERIFIED_DIR = RESULTS_DIR / "verified"
ENRICHED_DIR = RESULTS_DIR / "enriched"

# Result Files
HTML_RESULT_FILE = RESULTS_DIR / "lens_result.html"
SCREENSHOT_FILE = RESULTS_DIR / "lens_result.png"
SEARCH_RESULTS_CSV = RESULTS_DIR / "search_results.csv"
SOCIAL_RESULTS_CSV = RESULTS_DIR / "social_media_results.csv"
CLEAN_RESULTS_CSV = RESULTS_DIR / "clean_social_results.csv"
FINAL_REPORT_CSV = FINAL_DIR / "final_social_report.csv"
VERIFIED_RESULTS_CSV = VERIFIED_DIR / "verified_social_results.csv"
ENRICHED_RESULTS_CSV = ENRICHED_DIR / "enriched_social_results.csv"

# Configuration constants
SUPPORTED_IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp"]
SUPPORTED_SOCIAL_PLATFORMS = [
    "Instagram",
    "Facebook",
    "TikTok",
    "LinkedIn",
    "Pinterest",
    "X / Twitter",
    "Threads",
    "YouTube",
]

# Ensure critical directories exist
for d in [INPUT_DIR, RESULTS_DIR, FINAL_DIR, VERIFIED_DIR, ENRICHED_DIR]:
    d.mkdir(parents=True, exist_ok=True)
