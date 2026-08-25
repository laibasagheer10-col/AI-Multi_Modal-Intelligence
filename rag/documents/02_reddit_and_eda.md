# Phase 1 & 2: Reddit Data Scraping, Preprocessing & EDA

## Reddit Scraping Pipeline
- **Technology**: Microsoft Playwright with Chromium browser automation.
- **Scraper Implementation**: `src/data_collection/reddit_scraper.py`
- **Dynamic Search**: Users can specify search keywords in the Streamlit UI (e.g., `need flutter developer`, `python developer`, `react developer`).
- **Scraping Mechanism**:
  1. Launches Chromium browser (visible or headless mode).
  2. Navigates to Reddit search results and scrolls dynamically to discover relevant post links.
  3. Extracts lead fields: `title`, `author`, `subreddit`, `score`, `upvote_ratio`, `num_comments`, `created_utc`, `url`, `selftext`, and `search_keyword`.
  4. Saves raw exports to `data/raw/reddit_posts.csv` and `data/raw/reddit_posts.json`.

## Preprocessing & Data Cleaning
- **Cleaner Implementation**: `src/preprocessing/cleaner.py`
- **Cleaning Steps**:
  - Removes duplicate posts based on post URL and content hash.
  - Normalizes text (removes markdown formatting, excessive whitespace, and special characters).
  - Handles missing values in categorical and numerical attributes.
  - Validates schemas and exports clean datasets to `data/processed/reddit_clean.csv`.

## Exploratory Data Analysis (EDA)
- **EDA Implementation**: `src/eda/` (`overview.py`, `statistics.py`, `outliers.py`, `correlation.py`, `visualizations.py`).
- **Generated Reports & Plots**:
  - Missing value summaries and duplicate record audits (`reports/eda/missing_values.csv`).
  - Numerical statistics: mean, median, standard deviation, interquartile ranges (`reports/eda/numerical_statistics.csv`).
  - Outlier detection via IQR methods (`reports/eda/outlier_summary.csv`).
  - Correlation heatmaps across engagement metrics (score, comments, upvote ratio).
  - Generated visual figures: bar charts, box plots, histograms, line charts, and scatter plots saved in `reports/eda/figures/`.
  - Automated textual insight summaries saved to `reports/eda/insights.txt`.
