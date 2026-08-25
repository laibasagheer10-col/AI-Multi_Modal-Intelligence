from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
DEBUG_DIR = DATA_DIR / "debug"
BROWSER_PROFILE_DIR = BASE_DIR / "browser_profile"

# Ensure directories exist
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
DEBUG_DIR.mkdir(parents=True, exist_ok=True)
BROWSER_PROFILE_DIR.mkdir(parents=True, exist_ok=True)

# Default Scraper Settings
DEFAULT_SUBREDDIT = "DeveloperJobs"
DEFAULT_KEYWORD = "need flutter developer"
DEFAULT_LOCATION = "new york"
DEFAULT_POST_URLS = [
    "https://www.reddit.com/r/DeveloperJobs/comments/1u2n3zy/looking_for_an_experienced_flutter_developer/"
]

# Scraping Parameters
MAX_RESULTS = 50
SCROLL_PAGES = 2
HEADLESS = False  # Set True for background headless scraping
SLOW_MO = 70      # Milliseconds delay for human-like browsing
