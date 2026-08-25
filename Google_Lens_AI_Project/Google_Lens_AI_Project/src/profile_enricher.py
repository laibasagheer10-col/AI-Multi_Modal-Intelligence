import os
import re
import pandas as pd
from urllib.parse import urlparse


# ============================================================
# PROFILE ENRICHER
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_FILE = os.path.join(
    BASE_DIR,
    "data",
    "results",
    "verified",
    "verified_social_results.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "data",
    "results",
    "enriched"
)

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "enriched_social_results.csv"
)


# ============================================================
# EXTRACT USERNAME FROM URL
# ============================================================

def extract_username(platform, url):

    if not isinstance(url, str):
        return ""

    try:
        parsed = urlparse(url)
        path = parsed.path.strip("/")

        # -------------------------
        # TikTok
        # -------------------------
        if platform == "TikTok":

            match = re.search(r"@([^/]+)", path)

            if match:
                return "@" + match.group(1)

            return ""

        # -------------------------
        # Pinterest
        # -------------------------
        elif platform == "Pinterest":

            parts = path.split("/")

            if len(parts) >= 1 and parts[0]:
                return parts[0]

            return ""

        # -------------------------
        # LinkedIn
        # -------------------------
        elif platform == "LinkedIn":

            match = re.search(r"/in/([^/]+)", path)

            if match:
                return match.group(1)

            return ""

        # -------------------------
        # X / Twitter
        # -------------------------
        elif platform == "X / Twitter":

            parts = path.split("/")

            if parts and parts[0]:
                return "@" + parts[0]

            return ""

        # -------------------------
        # Facebook
        # -------------------------
        elif platform == "Facebook":

            parts = path.split("/")

            if parts and parts[0]:
                return parts[0]

            return ""

        # -------------------------
        # Instagram
        # -------------------------
        elif platform == "Instagram":

            # Instagram post/reel URLs do not normally
            # contain the username.
            if "/p/" in path or "/reel/" in path:
                return ""

            parts = path.split("/")

            if parts and parts[0]:
                return "@" + parts[0]

            return ""

        # -------------------------
        # YouTube
        # -------------------------
        elif platform == "YouTube":

            match = re.search(r"/@([^/]+)", path)

            if match:
                return "@" + match.group(1)

            return ""

    except Exception:
        return ""

    return ""


# ============================================================
# PROFILE TYPE
# ============================================================

def detect_profile_type(platform, url):

    if not isinstance(url, str):
        return "Unknown"

    if platform == "Instagram":

        if "/reel/" in url:
            return "Reel"

        if "/p/" in url:
            return "Post"

        return "Profile"

    if platform == "TikTok":

        if "/video/" in url:
            return "Video"

        if "/photo/" in url:
            return "Photo"

        if "/@" in url:
            return "Profile"

        return "Other"

    if platform == "Pinterest":

        if "/pin/" in url:
            return "Pin"

        return "Profile/Board"

    if platform == "Facebook":

        if "/photos/" in url:
            return "Photo/Page"

        return "Profile/Page"

    if platform == "LinkedIn":

        if "/in/" in url:
            return "Profile"

        return "Post"

    if platform == "YouTube":

        if "/shorts/" in url:
            return "Short"

        if "/watch" in url:
            return "Video"

        return "Channel"

    if platform == "X / Twitter":
        return "Profile"

    return "Unknown"


# ============================================================
# MAIN
# ============================================================

print("=" * 60)
print("PROFILE ENRICHER")
print("=" * 60)

if not os.path.exists(INPUT_FILE):

    print("\nERROR: Input CSV not found!")
    print(INPUT_FILE)
    exit()

print("\nInput CSV found:")
print(INPUT_FILE)


# Load CSV
df = pd.read_csv(INPUT_FILE)

print("\nResults loaded:")
print(len(df))


# ============================================================
# ENRICH DATA
# ============================================================

df["Extracted Username"] = df.apply(
    lambda row: extract_username(
        row.get("Platform", ""),
        row.get("URL", "")
    ),
    axis=1
)

df["Detected Type"] = df.apply(
    lambda row: detect_profile_type(
        row.get("Platform", ""),
        row.get("URL", "")
    ),
    axis=1
)


# ============================================================
# USERNAME STATUS
# ============================================================

df["Username Status"] = df["Extracted Username"].apply(
    lambda x: "Found" if isinstance(x, str) and x.strip() else "Not available from URL"
)


# ============================================================
# SAVE
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("ENRICHMENT SUMMARY")
print("=" * 60)

print("\nTotal results:", len(df))

print("\nUsernames found:")

found = (df["Username Status"] == "Found").sum()
not_found = (df["Username Status"] != "Found").sum()

print("Found:", found)
print("Not available:", not_found)


print("\nPlatform summary:")

print(
    df["Platform"]
    .value_counts()
    .to_string()
)


print("\nSample enriched results:")

for i, row in df.head(10).iterrows():

    print(f"\n[{i + 1}]")

    print("Platform:", row.get("Platform", ""))

    print(
        "Username:",
        row.get("Extracted Username", "")
        if row.get("Extracted Username", "")
        else "Not available"
    )

    print("Type:", row.get("Detected Type", ""))

    print("URL:", row.get("URL", ""))


print("\n" + "=" * 60)
print("ENRICHED RESULTS SAVED")
print("=" * 60)

print(OUTPUT_FILE)