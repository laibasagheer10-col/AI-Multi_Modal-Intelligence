"""
Pipeline and Service integration layer for Google Lens / Reverse Image Search.
Orchestrates the existing project scripts from Google_Lens_AI_Project without duplicating logic.
"""

from __future__ import annotations

import sys
import shutil
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Callable
import pandas as pd

from src.google_lens.config import (
    GOOGLE_LENS_SRC_DIR,
    INPUT_DIR,
    RESULTS_DIR,
    FINAL_DIR,
    VERIFIED_DIR,
    ENRICHED_DIR,
    HTML_RESULT_FILE,
    SCREENSHOT_FILE,
    SEARCH_RESULTS_CSV,
    SOCIAL_RESULTS_CSV,
    CLEAN_RESULTS_CSV,
    FINAL_REPORT_CSV,
    VERIFIED_RESULTS_CSV,
    ENRICHED_RESULTS_CSV,
    SUPPORTED_IMAGE_EXTENSIONS,
    SUPPORTED_SOCIAL_PLATFORMS,
)

logger = logging.getLogger(__name__)

# Ensure Google_Lens_AI_Project/src is in sys.path for direct import of existing modules
if str(GOOGLE_LENS_SRC_DIR.resolve()) not in sys.path:
    sys.path.insert(0, str(GOOGLE_LENS_SRC_DIR.resolve()))

# Import directly from original scripts
try:
    import lens_automation
    import result_extractor
    import social_media_filter
    import social_media_cleaner
    import result_analyzer
    import profile_verifier
except ImportError as exc:
    logger.warning("Failed importing one or more Google Lens modules: %s", exc)


@dataclass
class GoogleLensPipelineResult:
    """Encapsulates all outputs produced by a complete Google Lens search run."""
    success: bool = False
    error_message: Optional[str] = None
    image_path: Optional[Path] = None
    raw_results: List[Dict[str, str]] = field(default_factory=list)
    social_results: List[Dict[str, str]] = field(default_factory=list)
    clean_social_results: List[Dict[str, str]] = field(default_factory=list)
    final_results: List[Dict[str, str]] = field(default_factory=list)
    verified_results: List[Dict[str, str]] = field(default_factory=list)
    enriched_df: Optional[pd.DataFrame] = None
    platform_counts: Dict[str, int] = field(default_factory=dict)
    screenshot_path: Optional[Path] = None
    html_path: Optional[Path] = None
    report_files: Dict[str, Path] = field(default_factory=dict)


class GoogleLensService:
    """
    Service wrapper around the Google Lens project automation and parsing modules.
    Provides isolated execution, progress callbacks, and rich structured outputs.
    """

    def __init__(self):
        self.input_dir = INPUT_DIR
        self.results_dir = RESULTS_DIR
        self.final_dir = FINAL_DIR
        self.verified_dir = VERIFIED_DIR
        self.enriched_dir = ENRICHED_DIR

    def get_sample_images(self) -> List[Path]:
        """Returns all sample images found in the input directory."""
        images = []
        if self.input_dir.exists():
            for ext in SUPPORTED_IMAGE_EXTENSIONS:
                for file in self.input_dir.glob(f"*{ext}"):
                    if not file.name.startswith("current_search_image"):
                        images.append(file)
        return sorted(images, key=lambda x: x.name)

    def prepare_image(self, source_image: Path | str) -> Path:
        """
        Prepares the search image by copying it to data/input_images/current_search_image.<ext>.
        Matches the exact logic of app/app.py in Google_Lens_AI_Project.
        """
        source_path = Path(source_image).resolve()
        if not source_path.exists():
            raise FileNotFoundError(f"Selected image not found: {source_path}")

        ext = source_path.suffix.lower()
        if ext not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(
                f"Unsupported image format '{ext}'. "
                f"Allowed formats: {', '.join(SUPPORTED_IMAGE_EXTENSIONS)}"
            )

        self.input_dir.mkdir(parents=True, exist_ok=True)

        # Remove old temporary current_search_image files
        for f in self.input_dir.glob("current_search_image.*"):
            try:
                f.unlink()
            except Exception:
                pass

        destination = self.input_dir / f"current_search_image{ext}"
        shutil.copy2(source_path, destination)
        return destination

    def run_pipeline(
        self,
        image_path: Path | str,
        headless: bool = True,
        progress_callback: Optional[Callable[[int, int, str, str], None]] = None,
    ) -> GoogleLensPipelineResult:
        """
        Runs the full 6-step search, extraction, and verification pipeline.
        
        Args:
            image_path: Path to the image file to search.
            headless: Whether to run Playwright in headless mode.
            progress_callback: Callback function taking (step_idx, total_steps, title, description).
            
        Returns:
            GoogleLensPipelineResult containing all extracted data, reports, and status.
        """
        result = GoogleLensPipelineResult()
        total_steps = 7

        def update(step: int, title: str, desc: str):
            if progress_callback:
                progress_callback(step, total_steps, title, desc)

        try:
            # ----------------------------------------------------
            # Step 1: Prepare Image
            # ----------------------------------------------------
            update(1, "Step 1/7: Preparing image", "Formatting and staging image for search...")
            target_image = self.prepare_image(image_path)
            result.image_path = target_image

            # ----------------------------------------------------
            # Step 2: Google Lens Automation
            # ----------------------------------------------------
            update(2, "Step 2/7: Google Lens Automation", "Launching Chromium and searching Google Lens...")
            success = lens_automation.search_image(
                target_image,
                headless=headless,
                interactive=False
            )
            if not success or not HTML_RESULT_FILE.exists():
                raise RuntimeError(
                    "Google Lens search did not produce results. "
                    "Google may have presented a CAPTCHA or blocked the request."
                )

            result.html_path = HTML_RESULT_FILE
            if SCREENSHOT_FILE.exists():
                result.screenshot_path = SCREENSHOT_FILE

            # ----------------------------------------------------
            # Step 3: Extract Results (HTML -> CSV)
            # ----------------------------------------------------
            update(3, "Step 3/7: Extracting web results", "Parsing HTML DOM and extracting public URLs...")
            raw_results = result_extractor.extract_results(HTML_RESULT_FILE)
            result.raw_results = raw_results
            if raw_results:
                result_extractor.save_results(raw_results, SEARCH_RESULTS_CSV)

            # ----------------------------------------------------
            # Step 4: Social Media Filter
            # ----------------------------------------------------
            update(4, "Step 4/7: Filtering social media", "Detecting social media platforms (Instagram, TikTok, LinkedIn, YouTube, etc.)...")
            social_results = []
            if SEARCH_RESULTS_CSV.exists():
                social_media_filter.filter_social_media(SEARCH_RESULTS_CSV, SOCIAL_RESULTS_CSV)
                if SOCIAL_RESULTS_CSV.exists():
                    df_soc = pd.read_csv(SOCIAL_RESULTS_CSV)
                    social_results = df_soc.to_dict(orient="records")
            result.social_results = social_results

            # ----------------------------------------------------
            # Step 5: URL Cleaning & Deduplication
            # ----------------------------------------------------
            update(5, "Step 5/7: Cleaning results", "Canonicalizing URLs and eliminating duplicate trackers...")
            clean_results = []
            if SOCIAL_RESULTS_CSV.exists():
                social_media_cleaner.clean_results(SOCIAL_RESULTS_CSV, CLEAN_RESULTS_CSV)
                if CLEAN_RESULTS_CSV.exists():
                    df_clean = pd.read_csv(CLEAN_RESULTS_CSV)
                    clean_results = df_clean.to_dict(orient="records")
            result.clean_social_results = clean_results

            # ----------------------------------------------------
            # Step 6: Platform Analysis & Final Report
            # ----------------------------------------------------
            update(6, "Step 6/7: Analyzing platform metrics", "Aggregating platform counts and writing final report...")
            final_results = []
            if CLEAN_RESULTS_CSV.exists():
                final_results = result_analyzer.analyze_results(CLEAN_RESULTS_CSV)
                result_analyzer.save_analysis(final_results, FINAL_REPORT_CSV)
            result.final_results = final_results

            # ----------------------------------------------------
            # Step 7: Profile Verification & Enrichment
            # ----------------------------------------------------
            update(7, "Step 7/7: Profile verification", "Extracting usernames and categorizing result types...")
            verified_results = []
            if FINAL_REPORT_CSV.exists():
                verified_results = profile_verifier.verify_results(FINAL_REPORT_CSV)
                if verified_results:
                    profile_verifier.save_verified_results(verified_results, VERIFIED_RESULTS_CSV)
            result.verified_results = verified_results

            # Build enriched DataFrame if verified report exists
            if VERIFIED_RESULTS_CSV.exists():
                df_v = pd.read_csv(VERIFIED_RESULTS_CSV)
                # Map column names if needed
                col_map = {c.lower(): c for c in df_v.columns}
                p_col = col_map.get("platform", "platform")
                u_col = col_map.get("url", "url")
                
                # Apply username and type detection
                df_v["Extracted Username"] = df_v.apply(
                    lambda r: profile_verifier.extract_username(str(r.get(p_col, "")), str(r.get(u_col, ""))),
                    axis=1
                )
                df_v["Detected Type"] = df_v.apply(
                    lambda r: profile_verifier.detect_type(str(r.get(p_col, "")), str(r.get(u_col, ""))),
                    axis=1
                )
                df_v["Username Status"] = df_v["Extracted Username"].apply(
                    lambda x: "Found" if isinstance(x, str) and x.strip() else "Not available from URL"
                )
                df_v.to_csv(ENRICHED_RESULTS_CSV, index=False, encoding="utf-8-sig")
                result.enriched_df = df_v

            # Calculate platform counts
            counts: Dict[str, int] = {}
            for item in result.verified_results or result.clean_social_results:
                plat = item.get("platform", "Other")
                counts[plat] = counts.get(plat, 0) + 1
            result.platform_counts = counts

            # Store generated report file paths
            result.report_files = {
                "Search Results CSV": SEARCH_RESULTS_CSV,
                "Social Media Results CSV": SOCIAL_RESULTS_CSV,
                "Clean Results CSV": CLEAN_RESULTS_CSV,
                "Final Report CSV": FINAL_REPORT_CSV,
                "Verified Results CSV": VERIFIED_RESULTS_CSV,
                "Enriched Results CSV": ENRICHED_RESULTS_CSV,
            }

            result.success = True
            return result

        except Exception as exc:
            logger.exception("Google Lens pipeline error: %s", exc)
            result.success = False
            result.error_message = str(exc)
            return result

    def load_cached_results(self) -> Optional[GoogleLensPipelineResult]:
        """Loads the most recently generated results from the filesystem if present."""
        if not VERIFIED_RESULTS_CSV.exists() and not FINAL_REPORT_CSV.exists():
            return None

        result = GoogleLensPipelineResult(success=True)

        if HTML_RESULT_FILE.exists():
            result.html_path = HTML_RESULT_FILE
        if SCREENSHOT_FILE.exists():
            result.screenshot_path = SCREENSHOT_FILE

        if SEARCH_RESULTS_CSV.exists():
            try:
                df = pd.read_csv(SEARCH_RESULTS_CSV)
                result.raw_results = df.to_dict(orient="records")
            except Exception:
                pass

        if FINAL_REPORT_CSV.exists():
            try:
                df = pd.read_csv(FINAL_REPORT_CSV)
                result.final_results = df.to_dict(orient="records")
            except Exception:
                pass

        if VERIFIED_RESULTS_CSV.exists():
            try:
                df = pd.read_csv(VERIFIED_RESULTS_CSV)
                result.verified_results = df.to_dict(orient="records")
                result.enriched_df = df
            except Exception:
                pass

        if ENRICHED_RESULTS_CSV.exists():
            try:
                result.enriched_df = pd.read_csv(ENRICHED_RESULTS_CSV)
            except Exception:
                pass

        # Platform counts
        counts: Dict[str, int] = {}
        for item in result.verified_results or result.final_results:
            plat = item.get("platform", "Other")
            counts[plat] = counts.get(plat, 0) + 1
        result.platform_counts = counts

        result.report_files = {
            "Final Report CSV": FINAL_REPORT_CSV,
            "Verified Results CSV": VERIFIED_RESULTS_CSV,
            "Enriched Results CSV": ENRICHED_RESULTS_CSV,
        }
        return result
