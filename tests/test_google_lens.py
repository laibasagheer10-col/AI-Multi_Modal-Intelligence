import pytest
from pathlib import Path
import tempfile
import pandas as pd
from unittest.mock import patch, MagicMock

from src.google_lens.config import (
    GOOGLE_LENS_DIR,
    GOOGLE_LENS_SRC_DIR,
    INPUT_DIR,
    RESULTS_DIR,
    SUPPORTED_IMAGE_EXTENSIONS,
    SUPPORTED_SOCIAL_PLATFORMS,
)
from src.google_lens.pipeline import GoogleLensService, GoogleLensPipelineResult

# Import underlying scripts directly to verify their functionality
import sys
if str(GOOGLE_LENS_SRC_DIR.resolve()) not in sys.path:
    sys.path.insert(0, str(GOOGLE_LENS_SRC_DIR.resolve()))

import social_media_filter
import social_media_cleaner
import profile_verifier
import result_extractor


class TestGoogleLensModule:
    """Test suite for the Google Lens / Reverse Search integration."""

    def test_configuration_and_directories(self):
        """Verify directories and supported configuration constants."""
        assert GOOGLE_LENS_DIR.exists()
        assert GOOGLE_LENS_SRC_DIR.exists()
        assert ".jpg" in SUPPORTED_IMAGE_EXTENSIONS
        assert ".png" in SUPPORTED_IMAGE_EXTENSIONS
        assert "Instagram" in SUPPORTED_SOCIAL_PLATFORMS
        assert "TikTok" in SUPPORTED_SOCIAL_PLATFORMS
        assert "LinkedIn" in SUPPORTED_SOCIAL_PLATFORMS

    def test_service_initialization_and_sample_images(self):
        """Verify service loads sample images from input_images directory."""
        service = GoogleLensService()
        sample_images = service.get_sample_images()
        assert isinstance(sample_images, list)
        for img in sample_images:
            assert img.exists()
            assert img.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS

    def test_prepare_image_valid_and_invalid(self):
        """Verify image validation and preparation."""
        service = GoogleLensService()
        
        # Test invalid extension
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tmp:
            tmp.write(b"not an image")
            tmp_path = Path(tmp.name)
        
        try:
            with pytest.raises(ValueError, match="Unsupported image format"):
                service.prepare_image(tmp_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

        # Test valid image preparation
        sample_images = service.get_sample_images()
        if sample_images:
            target = service.prepare_image(sample_images[0])
            assert target.exists()
            assert target.name.startswith("current_search_image")

    def test_social_platform_detection(self):
        """Verify platform detection for various social media URLs."""
        assert social_media_filter.detect_platform("https://www.instagram.com/p/DUQ_ofaCGW5/") == "Instagram"
        assert social_media_filter.detect_platform("https://www.tiktok.com/@daily_facts724/video/7539411252746063106") == "TikTok"
        assert social_media_filter.detect_platform("https://www.youtube.com/watch?v=I9grTAQM2vw") == "YouTube"
        assert social_media_filter.detect_platform("https://in.pinterest.com/pin/474637248274187492/") == "Pinterest"
        assert social_media_filter.detect_platform("https://pk.linkedin.com/in/bilalabbas") == "LinkedIn"
        assert social_media_filter.detect_platform("https://twitter.com/bilalabbas/status/123456") == "X / Twitter"
        assert social_media_filter.detect_platform("https://www.randomsite.com/article/123") is None

    def test_url_cleaning(self):
        """Verify tracking parameters and fragments are cleaned."""
        dirty_url = "https://www.instagram.com/p/DUQ_ofaCGW5/?utm_source=ig_web_copy_link#fragment"
        clean = social_media_cleaner.clean_url(dirty_url)
        assert "#fragment" not in clean
        assert clean.startswith("https://www.instagram.com/p/DUQ_ofaCGW5")

    def test_profile_and_username_extraction(self):
        """Verify username extraction and content type detection."""
        # Instagram Reel
        ig_url = "https://www.instagram.com/reel/DYZKNEtMCtd/"
        assert profile_verifier.detect_type("Instagram", ig_url) == "Reel"

        # TikTok Profile
        tiktok_url = "https://www.tiktok.com/@daily_facts724/video/7539411252746063106"
        assert profile_verifier.detect_type("TikTok", tiktok_url) == "Video"
        assert profile_verifier.extract_username("TikTok", tiktok_url) == "@daily_facts724"

        # LinkedIn Profile
        linkedin_url = "https://pk.linkedin.com/in/bilal-abbas-khan"
        assert profile_verifier.detect_type("LinkedIn", linkedin_url) == "Profile"
        assert profile_verifier.extract_username("LinkedIn", linkedin_url) == "bilal-abbas-khan"

    def test_extract_results_from_html(self):
        """Verify extraction from HTML file."""
        html_file = RESULTS_DIR / "lens_result.html"
        if html_file.exists():
            results = result_extractor.extract_results(html_file)
            assert isinstance(results, list)
            for r in results[:5]:
                assert "title" in r
                assert "url" in r
                assert r["url"].startswith("http")

        # Also test with synthetic HTML containing links
        sample_html = "<html><body><a href='https://instagram.com/user1'>Profile 1</a><a href='https://youtube.com/watch?v=123'>Video</a></body></html>"
        temp_html = RESULTS_DIR / "temp_test_lens.html"
        temp_html.write_text(sample_html, encoding="utf-8")
        try:
            sample_results = result_extractor.extract_results(temp_html)
            assert isinstance(sample_results, list)
            assert len(sample_results) >= 1
        finally:
            if temp_html.exists():
                temp_html.unlink()

    def test_load_cached_results(self):
        """Verify loading cached results returns structured data."""
        service = GoogleLensService()
        cached = service.load_cached_results()
        if cached:
            assert isinstance(cached, GoogleLensPipelineResult)
            assert cached.success is True
            assert isinstance(cached.platform_counts, dict)
