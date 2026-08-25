from pathlib import Path
import csv


def detect_platform(url):
    url_lower = url.lower()

    if "instagram.com" in url_lower:
        return "Instagram"

    elif "facebook.com" in url_lower:
        return "Facebook"

    elif "tiktok.com" in url_lower:
        return "TikTok"

    elif "linkedin.com" in url_lower:
        return "LinkedIn"

    elif "pinterest.com" in url_lower:
        return "Pinterest"

    elif "twitter.com" in url_lower or "x.com" in url_lower:
        return "X / Twitter"

    elif "threads.net" in url_lower:
        return "Threads"

    elif "youtube.com" in url_lower:
        return "YouTube"

    else:
        return None


def filter_social_media(input_file, output_file):

    input_file = Path(input_file).resolve()
    output_file = Path(output_file).resolve()

    print("=" * 60)
    print("SOCIAL MEDIA RESULT FILTER")
    print("=" * 60)

    if not input_file.exists():

        print("\nERROR: CSV file not found!")
        print("Expected path:")
        print(input_file)

        return

    print("\nCSV file found:")
    print(input_file)

    social_results = []

    with open(
        input_file,
        "r",
        encoding="utf-8",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            title = row.get("title", "").strip()
            url = row.get("url", "").strip()

            platform = detect_platform(url)

            if platform:

                social_results.append({
                    "platform": platform,
                    "title": title,
                    "url": url
                })

    print("\nSocial media results found:")
    print(len(social_results))

    print("\n" + "=" * 60)
    print("SOCIAL MEDIA RESULTS")
    print("=" * 60)

    for i, result in enumerate(
        social_results,
        start=1
    ):

        print(f"\n[{i}]")

        print(
            "Platform:",
            result["platform"]
        )

        print(
            "Title:",
            result["title"]
        )

        print(
            "URL:",
            result["url"]
        )

    # Create output folder
    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save results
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
                "title",
                "url"
            ]
        )

        writer.writeheader()

        writer.writerows(
            social_results
        )

    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)

    print("\nSocial media results saved at:")
    print(output_file)


if __name__ == "__main__":

    input_file = (
        "../data/results/"
        "search_results.csv"
    )

    output_file = (
        "../data/results/"
        "social_media_results.csv"
    )

    filter_social_media(
        input_file,
        output_file
    )