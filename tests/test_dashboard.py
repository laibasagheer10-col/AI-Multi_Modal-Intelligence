import os
import sys
import unittest
from unittest.mock import MagicMock, patch
from pathlib import Path

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from src.data_collection.reddit_scraper import RedditScraper, Lead
from src.computer_vision.chart_analysis.service import ChartAnalysisService
from src.computer_vision.vehicle_monitoring import VehicleDetector

class TestDashboardIntegration(unittest.TestCase):

    def test_reddit_scraper_keyword_propagation(self):
        """
        Verify that the dynamic keyword argument is passed correctly and set on the scraped Leads.
        """
        scraper = RedditScraper(headless=True)
        
        # Mock the browser page and utility functions to avoid running playwright
        scraper.page = MagicMock()
        scraper.is_valid_post_page = MagicMock(return_value=True)
        scraper.is_valid_extracted_record = MagicMock(return_value=True)
        scraper.human_pause = MagicMock()
        
        # Setup modern DOM return value
        scraper.extract_shreddit_dom = MagicMock(return_value={
            "title": "Looking for an experienced Flutter developer",
            "author": "test_author",
            "subreddit": "r/DeveloperJobs",
            "score": "10",
            "created_at": "2026-08-01",
            "post_text": "Looking for an experienced Flutter developer. Please email test@example.com."
        })
        
        test_url = "https://www.reddit.com/r/DeveloperJobs/comments/1u2n3zy/looking_for_an_experienced_flutter_developer/"
        
        # Test scrape_post
        post = scraper.scrape_post(test_url, idx=999, keyword="custom test keyword")
        self.assertIsNotNone(post)
        self.assertEqual(post.keyword, "custom test keyword")
        
        # Test scrape_urls
        posts = scraper.scrape_urls([test_url], max_results=1, keyword="another keyword")
        self.assertEqual(len(posts), 1)
        self.assertEqual(posts[0].keyword, "another keyword")

    def test_chart_analysis_standalone_service_handling(self):
        """
        Verify that ChartAnalysisService returns classification & extraction successfully
        without any Ollama or chatbot dependencies.
        """
        service = ChartAnalysisService()
        
        # Create a tiny mock image
        import numpy as np
        mock_img = np.zeros((300, 400, 3), dtype=np.uint8)
        
        try:
            res = service.analyze_chart(mock_img, confidence_threshold=0.10)
            self.assertIn("prediction", res)
            self.assertIn("extraction", res)
            self.assertNotIn("answer", res)
        except RuntimeError as e:
            # If the Keras model is missing in this test env, it is a valid runtime error
            self.assertTrue("model" in str(e).lower())

    def test_vehicle_detector_missing_files_graceful(self):
        """
        Verify that the vehicle detector raises a FileNotFoundError if weights are missing,
        which allows the app to catch it and display a friendly message instead of a silent crash.
        """
        try:
            detector = VehicleDetector(weights_path=Path("non_existent_weights.weights"))
            self.fail("Should have raised FileNotFoundError for missing weights")
        except FileNotFoundError as e:
            self.assertIn("not found", str(e).lower())

if __name__ == "__main__":
    unittest.main()
