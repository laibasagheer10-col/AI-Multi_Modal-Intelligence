import sys
import unittest
from pathlib import Path
import pandas as pd
import numpy as np

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from src.data_collection.config import RAW_DATA_DIR, PROCESSED_DATA_DIR
from src.data_collection.reddit_scraper import (
    RedditPost,
    RedditScraper,
    is_reddit_post_url,
    normalize_reddit_post_url,
)
from src.preprocessing.cleaner import DataCleaner
from src.data_loader.loader import load_reddit_data
from src.eda.overview import get_dataset_overview, analyze_missing_values, analyze_duplicates
from src.eda.statistics import get_numerical_statistics, get_categorical_analysis, get_text_analysis
from src.eda.outliers import analyze_outliers
from src.eda.correlation import get_correlation_matrix
from src.eda.visualizations import generate_all_visualizations
from scripts.run_data_pipeline import run_pipeline
from scripts.run_eda import run_eda


class TestPhase1AndPhase2Pipeline(unittest.TestCase):

    def setUp(self):
        self.sample_data = pd.DataFrame([
            {
                "post_id": "RED-001",
                "subreddit": "DeveloperJobs",
                "title": "Need Flutter Developer Urgent",
                "post_text": "Looking for Flutter dev with 3+ years experience.",
                "author": "dev_recruiter",
                "score": 10,
                "created_at": "2026-08-01",
                "url": "https://www.reddit.com/r/DeveloperJobs/comments/111111/test_post_1/",
                "email": "test@example.com",
                "phone": "+1234567890",
                "website": "https://example.com",
                "matched_intent": "need, flutter",
            },
            {
                "post_id": "RED-002",
                "subreddit": "python",
                "title": "Hiring Python Django Developer",
                "post_text": "Need senior python backend developer.",
                "author": "py_company",
                "score": 25,
                "created_at": "2026-08-02",
                "url": "https://www.reddit.com/r/python/comments/222222/test_post_2/",
                "email": "hr@pycompany.com",
                "phone": "",
                "website": "",
                "matched_intent": "hiring, python",
            },
        ])

    def test_login_page_rejection(self):
        # Requirement: Login page title must be rejected
        login_data = {
            "title": "Log in to use old Reddit",
            "post_text": "Skip to main content Log in to use old Reddit",
            "author": "unknown",
            "subreddit": "unknown",
        }
        self.assertFalse(RedditScraper.is_valid_extracted_record(login_data))

    def test_error_page_rejection(self):
        # Requirement: Error page title must be rejected
        error_data = {
            "title": "Page not found - Reddit",
            "post_text": "Sorry, page not found",
            "author": "unknown",
            "subreddit": "unknown",
        }
        self.assertFalse(RedditScraper.is_valid_extracted_record(error_data))

    def test_valid_reddit_url_validation(self):
        valid_url = "https://www.reddit.com/r/DeveloperJobs/comments/1u2n3zy/looking_for_an_experienced_flutter_developer/"
        self.assertTrue(is_reddit_post_url(valid_url))
        self.assertEqual(normalize_reddit_post_url("https://old.reddit.com/r/DeveloperJobs/comments/1u2n3zy/test/"), "https://www.reddit.com/r/DeveloperJobs/comments/1u2n3zy/test/")

    def test_phase1_cleaning_and_validation(self):
        raw = pd.concat([self.sample_data, self.sample_data.iloc[[0]]], ignore_index=True)
        cleaner = DataCleaner(raw)
        clean_df, report = cleaner.clean()

        self.assertEqual(report["raw_records"], 3)
        self.assertEqual(report["duplicates_removed"], 1)
        self.assertEqual(report["clean_records"], 2)
        self.assertIn("url", report["final_columns"])

    def test_phase2_modules(self):
        overview = get_dataset_overview(self.sample_data)
        self.assertEqual(overview["rows"], 2)
        self.assertEqual(overview["columns_count"], 12)

        missing_df = analyze_missing_values(self.sample_data)
        self.assertEqual(len(missing_df), 12)

        dup_res = analyze_duplicates(self.sample_data)
        self.assertEqual(dup_res["total_duplicates"], 0)

        text_df, text_summary = get_text_analysis(self.sample_data)
        self.assertGreater(text_summary["avg_title_length"], 0)

        num_stats = get_numerical_statistics(text_df)
        self.assertIn("score", num_stats.index)

        outlier_df, outlier_sum = analyze_outliers(text_df)
        self.assertIn("score", outlier_df.index)

        corr_df = get_correlation_matrix(text_df)
        self.assertFalse(corr_df.empty)

        test_fig_dir = BASE_DIR / "reports" / "eda" / "test_figures"
        charts = generate_all_visualizations(self.sample_data, test_fig_dir)
        self.assertEqual(len(charts), 6)
        for key, path_str in charts.items():
            fig_path = Path(path_str)
            self.assertTrue(fig_path.exists())
            self.assertGreater(fig_path.stat().st_size, 0)

    def test_edge_case_missing_values(self):
        df_nan = self.sample_data.copy()
        df_nan.loc[0, "score"] = np.nan
        df_nan.loc[0, "title"] = None
        cleaner = DataCleaner(df_nan)
        clean_df, report = cleaner.clean()
        self.assertIsNotNone(clean_df)

    def test_edge_case_duplicate_rows(self):
        df_dup = pd.concat([self.sample_data] * 3, ignore_index=True)
        dup_res = analyze_duplicates(df_dup)
        self.assertEqual(dup_res["total_duplicates"], 4)

    def test_edge_case_empty_dataset(self):
        empty_df = pd.DataFrame(columns=["post_id", "subreddit", "title", "post_text", "author", "score", "created_at", "url"])
        overview = get_dataset_overview(empty_df)
        self.assertEqual(overview["rows"], 0)

        cleaner = DataCleaner(empty_df)
        clean_df, report = cleaner.clean()
        self.assertEqual(report["clean_records"], 0)

        num_stats = get_numerical_statistics(empty_df)
        self.assertTrue(num_stats.empty)

    def test_edge_case_constant_column(self):
        const_df = self.sample_data.copy()
        const_df["score"] = 5
        corr_df = get_correlation_matrix(const_df)
        self.assertIsNotNone(corr_df)

    def test_e2e_pipeline_integration(self):
        # 1. Run Data Pipeline (Phase 1) with real target URL
        run_pipeline(urls=["https://www.reddit.com/r/DeveloperJobs/comments/1u2n3zy/looking_for_an_experienced_flutter_developer/"])
        processed_csv = PROCESSED_DATA_DIR / "reddit_clean.csv"
        self.assertTrue(processed_csv.exists())
        self.assertGreater(processed_csv.stat().st_size, 0)

        # Verify extracted record is NOT the login page
        df_clean = pd.read_csv(processed_csv)
        self.assertGreater(len(df_clean), 0)
        scraped_title = df_clean.iloc[0]["title"]
        self.assertNotIn("log in to use old reddit", str(scraped_title).lower())
        self.assertIn("looking for an experienced flutter developer", str(scraped_title).lower())

        # 2. Reusable Loader Check
        loaded_df = load_reddit_data()
        self.assertGreater(len(loaded_df), 0)

        # 3. Run EDA Pipeline (Phase 2)
        run_eda()
        insights_file = BASE_DIR / "reports" / "eda" / "insights.txt"
        self.assertTrue(insights_file.exists())
        self.assertGreater(insights_file.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
