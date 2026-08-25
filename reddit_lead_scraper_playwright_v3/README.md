# Reddit Lead Scraper Playwright v3 - Post Link Mode

This version fixes the main issue: search URLs are only used for discovery. The saved lead link is always the real Reddit post permalink like:

`https://www.reddit.com/r/DeveloperJobs/comments/.../.../`

It also supports direct post URL scraping, so you can paste a real Reddit post link and avoid Reddit search pages.

## Install

```powershell
cd C:\Users\CC\Downloads\reddit_lead_scraper_playwright_v3_post_links
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
python -m playwright install chromium
python main.py
```

## Modes

1. Keyword search discovery, then open real post links
2. Direct Reddit post URL
3. Text file of Reddit post URLs

## Best direct-post test

Paste a link like:

`https://www.reddit.com/r/DeveloperJobs/comments/1u2n3zy/looking_for_an_experienced_flutter_developer/`

## Output

Files are saved in:

`data/output/`

Debug screenshots are saved in:

`data/debug/`
