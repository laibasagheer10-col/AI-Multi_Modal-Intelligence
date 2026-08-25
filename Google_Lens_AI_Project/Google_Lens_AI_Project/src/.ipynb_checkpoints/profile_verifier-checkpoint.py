from pathlib import Path
import csv
import re
from urllib.parse import urlparse


def detect_type(platform, url):
    """
    Detect whether the URL looks like a profile,
    post, reel, video, page, etc.
    """

    url_lower = url.lower()

    if platform == "Instagram":

        if "/reel/" in url_lower:
            return "Reel"

        if "/p/" in url_lower:
            return "Post"

        if "/stories/" in url_lower:
            return "Story"

        return "Profile"

    elif platform == "Facebook":

        if "/photos/" in url_lower:
            return "Photo/Page"

        if "/posts/" in url_lower:
            return "Post"

        if "/videos/" in url_lower:
            return "Video"

        return "Profile/Page"

    elif platform == "TikTok":

        if "/video/" in url_lower:
            return "Video"

        if "/photo/" in url_lower:
            return "Photo"

        if "/discover/" in url_lower:
            return "Discover"

        return "Profile"

    elif platform == "Pinterest":

        if "/pin/" in url_lower:
            return "Pin"

        return "Profile/Board"

    elif platform == "LinkedIn":

        if "/in/" in url_lower:
            return "Profile"

        if "/posts/" in url_lower:
            return "Post"

        return "LinkedIn Page"

    elif platform == "YouTube":

        if "/watch" in url_lower:
            return "Video"

        if "/shorts/" in url_lower:
            return "Short"

        return "Channel"

    elif platform == "X / Twitter":

        if "/status/" in url_lower:
            return "Post"

        return "Profile"

    return "Unknown"


def extract_username(platform, url):
    """
    Try to extract username/profile identifier
    from the URL.
    """

    try:

        parsed = urlparse(url)

        path = parsed.path.strip("/")

        if not path:
            return ""

        parts = path.split("/")

        if platform == "Instagram":

            # /username
            # /p/post_id
            # /reel/reel_id
            if parts[0] not in ["p", "reel", "stories"]:
                return parts[0]

        elif platform == "TikTok":

            if parts[0].startswith("@"):
                return parts[0]

        elif platform == "Pinterest":

            if parts[0] not in ["pin"]:
                return parts[0]

        elif platform == "LinkedIn":

            if parts[0] == "in" and len(parts) > 1:
                return parts[1]

        elif platform == "X / Twitter":

            if parts[0] not in ["i"]:
                return "@" + parts[0]

        elif platform == "Facebook":

            return parts[0]

        elif platform == "YouTube":

            if parts[0] == "@" and len(parts) > 1:
                return parts[1]

            if parts[0].startswith("@"):
                return parts[0]

    except Exception:
        pass

    return ""


def verify_results(input_file):

    input_file = Path(input_file).resolve()

    print("\n" + "=" * 60)
    print("SOCIAL MEDIA PROFILE VERIFIER")
    print("=" * 60)

    if not input_file.exists():

        print("\nERROR: Input CSV not found!")
        print("Expected path:")
        print(input_file)

        return []

    print("\nInput CSV found:")
    print(input_file)

    results = []

    with open(
        input_file,
        "r",
        encoding="utf-8",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            platform = row.get(
                "platform",
                ""
            ).strip()

            title = row.get(
                "title",
                ""
            ).strip()

            url = row.get(
                "url",
                ""
            ).strip()

            if not url:
                continue

            result_type = detect_type(
                platform,
                url
            )

            username = extract_username(
                platform,
                url
            )

            results.append({

                "platform": platform,

                "username": username,

                "result_type": result_type,

                "title": title,

                "url": url,

                "status": "Possible Match"

            })

    print(
        "\nResults analyzed:",
        len(results)
    )

    print("\nVERIFIED STRUCTURE")
    print("=" * 60)

    for i, result in enumerate(
        results,
        start=1
    ):

        print(f"\n[{i}]")

        print(
            "Platform:",
            result["platform"]
        )

        print(
            "Username:",
            result["username"]
        )

        print(
            "Type:",
            result["result_type"]
        )

        print(
            "Status:",
            result["status"]
        )

        print(
            "URL:",
            result["url"]
        )

    return results


def save_verified_results(
    results,
    output_file
):

    output_file = Path(
        output_file
    ).resolve()

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        output_file,
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,

            fieldnames=[
                "platform",
                "username",
                "result_type",
                "title",
                "url",
                "status"
            ]
        )

        writer.writeheader()

        writer.writerows(
            results
        )

    print("\n" + "=" * 60)
    print("VERIFICATION REPORT SAVED")
    print("=" * 60)

    print("\nFile:")
    print(output_file)


if __name__ == "__main__":

    input_file = (
        "../data/results/"
        "final/final_social_report.csv"
    )

    output_file = (
        "../data/results/"
        "verified/"
        "verified_social_results.csv"
    )

    results = verify_results(
        input_file
    )

    if results:

        save_verified_results(
            results,
            output_file
        )

    else:

        print(
            "\nNo results available."
        )