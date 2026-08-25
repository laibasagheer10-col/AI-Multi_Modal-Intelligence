from __future__ import annotations

import csv
import re
import time
import random
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import quote_plus, urljoin, urlparse

import pandas as pd
import phonenumbers
from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeoutError

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "data" / "output"
DEBUG_DIR = BASE_DIR / "data" / "debug"
USER_DATA_DIR = BASE_DIR / "browser_profile"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DEBUG_DIR.mkdir(parents=True, exist_ok=True)
USER_DATA_DIR.mkdir(parents=True, exist_ok=True)

BUYER_INTENT = [
    "need", "looking for", "required", "require", "want to hire", "hiring",
    "can someone", "anyone know", "recommend", "seeking", "project", "build",
    "develop", "developer needed", "freelancer", "contract", "budget", "urgent",
]

SERVICE_TERMS = [
    "flutter", "mobile app", "app developer", "website", "web developer", "web app",
    "ai", "machine learning", "ml", "chatbot", "automation", "software", "crm",
    "ecommerce", "shopify", "wordpress", "react", "python", "django", "laravel",
]

NEGATIVE_TERMS = [
    "tutorial", "course", "bootcamp", "training", "learn", "roadmap", "resume",
    "cv", "internship", "intern", "entry level", "salary", "interview question",
    "portfolio review", "homework", "assignment", "exam", "class", "youtube",
    "udemy", "free course", "placement", "leetcode", "how do i become",
]

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
URL_RE = re.compile(r"https?://[^\s)\]}>,]+", re.IGNORECASE)
COMMENTS_RE = re.compile(r"https?://(?:www\.|old\.|new\.)?reddit\.com/r/[^/]+/comments/[^\s?#]+(?:/[^\s?#/]+)?/?", re.IGNORECASE)
RELATIVE_COMMENTS_RE = re.compile(r"^/r/[^/]+/comments/", re.IGNORECASE)


@dataclass
class Lead:
    lead_id: str
    source: str
    keyword: str
    search_query: str
    location: str
    lead_score: int
    lead_quality: str
    title: str
    subreddit: str
    author: str
    posted: str
    description: str
    link: str
    email: str
    phone: str
    whatsapp: str
    website: str
    contact_status: str
    matched_intent: str
    negative_flags: str
    call_status: str = "Pending"
    agent_notes: str = ""


def clean_text(text: Optional[str]) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()


def normalize_reddit_post_url(url: str) -> str:
    """Return clean www.reddit.com post permalink, not a search URL."""
    if not url:
        return ""
    url = url.strip()
    if url.startswith("/"):
        url = urljoin("https://www.reddit.com", url)
    # Reddit often gives old/new/www variants. Normalize to www.
    url = re.sub(r"https?://(?:old\.|new\.)reddit\.com", "https://www.reddit.com", url, flags=re.I)
    url = re.sub(r"https?://reddit\.com", "https://www.reddit.com", url, flags=re.I)
    # Remove query/hash.
    parsed = urlparse(url)
    clean = f"{parsed.scheme or 'https'}://{parsed.netloc}{parsed.path}"
    clean = clean.rstrip("/") + "/"
    return clean


def is_reddit_post_url(url: str) -> bool:
    url = normalize_reddit_post_url(url)
    return bool(COMMENTS_RE.match(url))


def to_old_reddit_url(url: str) -> str:
    url = normalize_reddit_post_url(url)
    return url.replace("https://www.reddit.com", "https://old.reddit.com")


def extract_emails(text: str) -> List[str]:
    seen: List[str] = []
    for email in EMAIL_RE.findall(text or ""):
        email = email.lower().strip()
        if email not in seen:
            seen.append(email)
    return seen


def extract_websites(text: str) -> List[str]:
    seen: List[str] = []
    for url in URL_RE.findall(text or ""):
        url = url.rstrip(".,;:)")
        if "reddit.com" in url.lower():
            continue
        if url not in seen:
            seen.append(url)
    return seen


def extract_phones(text: str, default_region: str = "US") -> List[str]:
    phones: List[str] = []
    text = text or ""
    try:
        for match in phonenumbers.PhoneNumberMatcher(text, default_region):
            formatted = phonenumbers.format_number(match.number, phonenumbers.PhoneNumberFormat.INTERNATIONAL)
            if formatted not in phones:
                phones.append(formatted)
    except Exception:
        pass
    fallback = re.findall(r"(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{2,4}\)?[-.\s]?)?\d{3,4}[-.\s]?\d{4}", text)
    for phone in fallback:
        digits = re.sub(r"\D", "", phone)
        if len(digits) >= 7 and phone.strip() not in phones:
            phones.append(phone.strip())
    return phones


def score_lead(title: str, description: str, keyword: str, location: str) -> Dict[str, object]:
    text = f"{title} {description}".lower()
    keyword_terms = [part for part in re.split(r"\s+", keyword.lower()) if len(part) > 2]
    matched = [term for term in BUYER_INTENT if term in text]
    service = [term for term in SERVICE_TERMS if term in text]
    negatives = [term for term in NEGATIVE_TERMS if term in text]

    score = 0
    if keyword.lower() in text:
        score += 25
    elif any(term in text for term in keyword_terms):
        score += 12
    if location and location.lower() in text:
        score += 8
    score += min(len(matched) * 12, 40)
    score += min(len(service) * 8, 25)
    if "budget" in text or "$" in text or "paid" in text:
        score += 10
    if "urgent" in text or "asap" in text:
        score += 10
    if extract_emails(text) or extract_phones(text):
        score += 10
    score -= min(len(negatives) * 18, 60)
    score = max(0, min(100, score))

    if score >= 70:
        quality = "High"
    elif score >= 45:
        quality = "Medium"
    elif score >= 25:
        quality = "Low"
    else:
        quality = "Reject"

    return {
        "score": score,
        "quality": quality,
        "matched": ", ".join(matched + service),
        "negatives": ", ".join(negatives),
    }


class RedditPostLinkScraper:
    def __init__(self, headless: bool = False, slow_mo: int = 70):
        self.headless = headless
        self.slow_mo = slow_mo
        self.playwright = None
        self.context = None
        self.page = None

    def __enter__(self):
        self.playwright = sync_playwright().start()
        self.context = self.playwright.chromium.launch_persistent_context(
            user_data_dir=str(USER_DATA_DIR),
            headless=self.headless,
            slow_mo=self.slow_mo,
            viewport={"width": 1365, "height": 768},
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            ),
        )
        self.page = self.context.new_page()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            if self.context:
                self.context.close()
        finally:
            if self.playwright:
                self.playwright.stop()

    def human_pause(self, low: float = 1.0, high: float = 2.8):
        time.sleep(random.uniform(low, high))

    def scroll(self, rounds: int):
        for _ in range(max(1, rounds)):
            self.page.mouse.wheel(0, random.randint(700, 1300))
            self.human_pause(1.2, 2.8)

    def body_text(self) -> str:
        try:
            return clean_text(self.page.locator("body").inner_text(timeout=7000))
        except Exception:
            return ""

    def check_blocked(self) -> bool:
        text = self.body_text().lower()
        blocked_words = [
            "too many requests", "whoa there", "rate limited", "captcha", "blocked",
            "enable javascript", "unusual traffic", "something went wrong",
        ]
        return any(word in text for word in blocked_words)

    def build_search_urls(self, search_query: str) -> List[str]:
        q = quote_plus(search_query)
        return [
            # old reddit usually returns real /comments/ links in anchors.
            f"https://old.reddit.com/search?q={q}&restrict_sr=&sort=new&t=year",
            # modern Reddit fallback. We only extract post permalinks from it.
            f"https://www.reddit.com/search/?q={q}&type=link&sort=new",
        ]

    def discover_post_links(self, search_query: str, pages: int, max_links: int) -> List[str]:
        """Open search pages only to collect actual /r/.../comments/... permalinks."""
        links: List[str] = []
        seen = set()

        for source_url in self.build_search_urls(search_query):
            print(f"Discovery page: {source_url}")
            try:
                self.page.goto(source_url, wait_until="domcontentloaded", timeout=60000)
                self.human_pause(3, 6)
                self.scroll(pages)
                debug_file = DEBUG_DIR / f"discover_{int(time.time())}.png"
                self.page.screenshot(path=str(debug_file), full_page=True)
            except Exception as e:
                print(f"Discovery failed: {e}")
                continue

            if self.check_blocked():
                print("Reddit search/discovery page looks blocked. Use direct post URL mode or URLs file mode.")
                continue

            hrefs = self.page.evaluate(
                """
                () => Array.from(document.querySelectorAll('a[href]')).map(a => a.href || a.getAttribute('href'))
                """
            )
            for href in hrefs:
                if not href:
                    continue
                href = str(href)
                if "/comments/" not in href or "/r/" not in href:
                    continue
                post_url = normalize_url_js_equivalent(href)
                if not post_url or post_url in seen:
                    continue
                seen.add(post_url)
                links.append(post_url)
                print(f"  Found post link: {post_url}")
                if len(links) >= max_links:
                    return links

            if links:
                return links

        return links

    def scrape_post(self, post_url: str, keyword: str, search_query: str, location: str, idx: int, min_score: int) -> Optional[Lead]:
        post_url = normalize_reddit_post_url(post_url)
        if not is_reddit_post_url(post_url):
            print(f"Skip non-post URL: {post_url}")
            return None

        # Try old reddit version first because selectors/text are easier and less JS-heavy.
        urls_to_try = [to_old_reddit_url(post_url), post_url]
        page_text = ""
        final_url = post_url
        blocked = False

        for url in urls_to_try:
            print(f"Opening post: {url}")
            try:
                self.page.goto(url, wait_until="domcontentloaded", timeout=60000)
                self.human_pause(2.5, 5.0)
                debug_file = DEBUG_DIR / f"post_{idx}_{int(time.time())}.png"
                self.page.screenshot(path=str(debug_file), full_page=True)
                if self.check_blocked():
                    blocked = True
                    continue
                page_text = self.body_text()
                final_url = normalize_reddit_post_url(url)
                if len(page_text) > 100:
                    break
            except Exception as e:
                print(f"Post open failed: {e}")
                continue

        if blocked and not page_text:
            print("Post page blocked/rate-limited.")
            return None
        if len(page_text) < 50:
            print("Post page text too short; skipped.")
            return None

        title, subreddit, author, posted, description = self.extract_post_fields(page_text)
        if not title:
            title = self.extract_title_from_url(post_url)
        if not description:
            description = page_text[:2500]

        return self.make_lead(idx, keyword, search_query, location, title, subreddit, author, posted, description, post_url, min_score)

    def extract_post_fields(self, text: str) -> Tuple[str, str, str, str, str]:
        lines = [clean_text(x) for x in text.splitlines() if clean_text(x)]
        joined = "\n".join(lines)
        title = ""
        subreddit = ""
        author = ""
        posted = ""

        # Try DOM-based extraction first.
        try:
            title = clean_text(self.page.locator("a.title, h1, h2, shreddit-title, [slot='title']").first.inner_text(timeout=2500))
        except Exception:
            title = ""
        try:
            subreddit = clean_text(self.page.locator("a.subreddit, a[href^='/r/'], a[href*='reddit.com/r/']").first.inner_text(timeout=1500))
        except Exception:
            subreddit = ""
        try:
            author = clean_text(self.page.locator("a.author, a[href^='/user/'], a[href*='/user/']").first.inner_text(timeout=1500))
        except Exception:
            author = ""
        try:
            posted = clean_text(self.page.locator("time").first.inner_text(timeout=1500))
        except Exception:
            posted = ""

        if not title:
            for line in lines[:20]:
                if 8 <= len(line) <= 180 and not line.lower().startswith(("reddit", "log in", "sign up", "advertise")):
                    title = line
                    break

        # Description: use visible body text but remove common nav noise.
        noise = [
            "Log In", "Sign Up", "Get App", "Advertise", "Skip to main content",
            "Open menu", "Reddit", "Expand user menu", "Back to Reddit",
        ]
        filtered_lines = []
        for line in lines:
            if line in noise:
                continue
            if title and line == title:
                continue
            filtered_lines.append(line)
        description = " ".join(filtered_lines[:80])
        return title, subreddit, author, posted, clean_text(description)

    @staticmethod
    def extract_title_from_url(url: str) -> str:
        path = urlparse(url).path.strip("/").split("/")
        if len(path) >= 5:
            slug = path[4].replace("_", " ").replace("-", " ")
            return slug.title()
        return "Reddit Post"

    def make_lead(self, idx: int, keyword: str, search_query: str, location: str, title: str, subreddit: str, author: str, posted: str, description: str, link: str, min_score: int) -> Lead:
        text = f"{title} {description}"
        emails = extract_emails(text)
        phones = extract_phones(text)
        websites = extract_websites(text)
        whatsapp = [p for p in phones if "whatsapp" in text.lower()]
        score = score_lead(title, description, keyword, location)
        contact_status = "Not Found"
        if emails and phones:
            contact_status = "Email and Phone Found"
        elif emails:
            contact_status = "Email Found"
        elif phones:
            contact_status = "Phone Found"
        elif websites:
            contact_status = "Website Found"

        quality = str(score["quality"])
        if int(score["score"]) < min_score:
            quality = "Reject"

        return Lead(
            lead_id=f"RED-{datetime.now().strftime('%Y%m%d%H%M%S')}-{idx}",
            source="Reddit",
            keyword=keyword,
            search_query=search_query,
            location=location,
            lead_score=int(score["score"]),
            lead_quality=quality,
            title=title[:300],
            subreddit=subreddit,
            author=author,
            posted=posted,
            description=description[:2500],
            link=normalize_reddit_post_url(link),
            email=", ".join(emails[:3]),
            phone=", ".join(phones[:3]),
            whatsapp=", ".join(whatsapp[:3]),
            website=", ".join(websites[:3]),
            contact_status=contact_status,
            matched_intent=str(score["matched"]),
            negative_flags=str(score["negatives"]),
        )

    def scrape_from_keyword(self, keyword: str, location: str, pages: int, max_results: int, min_score: int) -> List[Lead]:
        search_query = f"{keyword} {location}".strip()
        post_links = self.discover_post_links(search_query, pages=pages, max_links=max_results * 2)
        if not post_links:
            print("No post links discovered. Try direct post URL mode or login manually in headed browser.")
            return []
        return self.scrape_from_urls(post_links, keyword, search_query, location, max_results, min_score)

    def scrape_from_urls(self, urls: List[str], keyword: str, search_query: str, location: str, max_results: int, min_score: int) -> List[Lead]:
        leads: List[Lead] = []
        seen = set()
        for idx, url in enumerate(urls, start=1):
            post_url = normalize_reddit_post_url(url)
            if not is_reddit_post_url(post_url) or post_url in seen:
                continue
            seen.add(post_url)
            lead = self.scrape_post(post_url, keyword, search_query, location, idx, min_score)
            if lead:
                leads.append(lead)
            if len([x for x in leads if x.lead_quality != "Reject"]) >= max_results:
                break
            self.human_pause(1.5, 3.5)
        return self.deduplicate(leads)[:max_results]

    @staticmethod
    def deduplicate(leads: List[Lead]) -> List[Lead]:
        seen = set()
        unique = []
        for lead in sorted(leads, key=lambda x: x.lead_score, reverse=True):
            key = lead.link or f"{lead.title}-{lead.subreddit}"
            if key in seen:
                continue
            seen.add(key)
            unique.append(lead)
        return unique


def normalize_url_js_equivalent(href: str) -> str:
    """Helper used after JS href extraction."""
    return normalize_reddit_post_url(href)


def load_urls_from_file(path: str) -> List[str]:
    file_path = Path(path.strip().strip('"'))
    if not file_path.exists():
        print(f"URL file not found: {file_path}")
        return []
    urls = []
    for line in file_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if line and "reddit.com/r/" in line and "/comments/" in line:
            urls.append(line)
    return urls


def export(leads: List[Lead], keyword: str) -> Dict[str, str]:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_keyword = re.sub(r"[^a-zA-Z0-9]+", "_", keyword).strip("_")[:40] or "reddit"
    raw_rows = [asdict(lead) for lead in leads]
    filtered_rows = [asdict(lead) for lead in leads if lead.lead_quality != "Reject"]

    raw_csv = OUTPUT_DIR / f"reddit_raw_{safe_keyword}_{ts}.csv"
    filtered_csv = OUTPUT_DIR / f"reddit_filtered_{safe_keyword}_{ts}.csv"
    raw_xlsx = OUTPUT_DIR / f"reddit_raw_{safe_keyword}_{ts}.xlsx"
    filtered_xlsx = OUTPUT_DIR / f"reddit_filtered_{safe_keyword}_{ts}.xlsx"

    columns = list(Lead.__dataclass_fields__.keys())
    pd.DataFrame(raw_rows, columns=columns).to_csv(raw_csv, index=False, encoding="utf-8-sig")
    pd.DataFrame(filtered_rows, columns=columns).to_csv(filtered_csv, index=False, encoding="utf-8-sig")
    pd.DataFrame(raw_rows, columns=columns).to_excel(raw_xlsx, index=False)
    pd.DataFrame(filtered_rows, columns=columns).to_excel(filtered_xlsx, index=False)

    return {
        "raw_csv": str(raw_csv),
        "filtered_csv": str(filtered_csv),
        "raw_xlsx": str(raw_xlsx),
        "filtered_xlsx": str(filtered_xlsx),
    }


def ask(prompt: str, default: str) -> str:
    value = input(f"{prompt} [{default}]: ").strip()
    return value or default


def main():
    print("REDDIT LEAD SCRAPER - PLAYWRIGHT V3 POST LINK MODE")
    print("Important: search pages are used only to discover real /comments/ post links.")
    print("Best mode if Reddit search blocks you: choose direct post URL or URL file mode.\n")

    mode = ask("Mode: 1=keyword search, 2=direct post URL, 3=URLs text file", "2")
    keyword = ask("Enter keyword", "need flutter developer")
    location = ask("Enter location", "new york")
    pages = int(ask("How many scroll/page rounds for search discovery", "2"))
    max_results = int(ask("Maximum results", "50"))
    min_score = int(ask("Minimum lead score", "30"))
    headless_answer = ask("Run hidden/headless? yes/no", "no").lower()
    headless = headless_answer in ["yes", "y", "true", "1"]

    with RedditPostLinkScraper(headless=headless) as scraper:
        if mode == "1":
            leads = scraper.scrape_from_keyword(keyword=keyword, location=location, pages=pages, max_results=max_results, min_score=min_score)
        elif mode == "2":
            url = ask("Paste actual Reddit post URL", "https://www.reddit.com/r/DeveloperJobs/comments/1u2n3zy/looking_for_an_experienced_flutter_developer/")
            leads = scraper.scrape_from_urls([url], keyword=keyword, search_query=url, location=location, max_results=max_results, min_score=min_score)
        else:
            url_file = ask("Enter text file path containing Reddit post URLs", "reddit_urls.txt")
            urls = load_urls_from_file(url_file)
            leads = scraper.scrape_from_urls(urls, keyword=keyword, search_query=url_file, location=location, max_results=max_results, min_score=min_score)

    files = export(leads, keyword)
    filtered = [lead for lead in leads if lead.lead_quality != "Reject"]
    print("\nDONE")
    print(f"Raw results: {len(leads)}")
    print(f"Filtered leads: {len(filtered)}")
    print("Files:")
    for key, path in files.items():
        print(f"  {key}: {path}")


if __name__ == "__main__":
    main()
