import sys
from pathlib import Path

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import pandas as pd
from src.data_collection.config import DEFAULT_POST_URLS, MAX_RESULTS
from src.data_collection.reddit_scraper import RedditScraper
from src.preprocessing.cleaner import DataCleaner
from src.data_loader.loader import load_reddit_data


def run_pipeline(urls=None):
    print("====================================")
    print("      REDDIT DATA PIPELINE          ")
    print("====================================\n")

    urls = urls or DEFAULT_POST_URLS

    print("1. Scraping started...")
    with RedditScraper(headless=False) as scraper:
        posts = scraper.scrape_urls(urls, max_results=MAX_RESULTS)
        raw_csv, raw_json = scraper.save_raw_data(posts, filename_prefix="reddit_posts")

    raw_df = pd.read_csv(raw_csv)
    print(f"   Raw records collected: {len(raw_df)}")

    print("\n2. Cleaning data...")
    cleaner = DataCleaner(raw_df)
    clean_df, report = cleaner.clean()
    processed_csv = cleaner.save_processed_data("reddit_clean.csv")

    print("\n3. Validation Report:")
    print(f"   - Raw Records: {report['raw_records']}")
    print(f"   - Duplicates Removed: {report['duplicates_removed']}")
    print(f"   - Invalid Records Removed: {report['invalid_records']}")
    print(f"   - Missing Values: {report['missing_values']}")
    print(f"   - Processed Records: {report['clean_records']}")
    print(f"   - Dataset Shape: {report['final_shape']}")

    print("\n4. Saved Files:")
    print(f"   - Raw CSV: {raw_csv}")
    print(f"   - Raw JSON: {raw_json}")
    print(f"   - Processed CSV: {processed_csv}")

    print("\n5. Testing Reusable Data Loader...")
    test_loaded_df = load_reddit_data()
    print(f"   Loaded dataset successfully. Rows: {len(test_loaded_df)}")

    print("\n====================================")
    print("Pipeline completed successfully.")
    print("====================================")


if __name__ == "__main__":
    run_pipeline()
