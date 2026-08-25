from pathlib import Path
import csv
from urllib.parse import urlsplit, urlunsplit


def clean_url(url):
    """
    Remove unnecessary URL fragments and parameters
    that create duplicate results.
    """

    try:
        parts = urlsplit(url)

        clean = urlunsplit((
            parts.scheme,
            parts.netloc,
            parts.path.rstrip("/"),
            parts.query,
            ""
        ))

        return clean

    except Exception:
        return url


def clean_results(input_file, output_file):

    input_file = Path(input_file).resolve()
    output_file = Path(output_file).resolve()

    print("=" * 60)
    print("SOCIAL MEDIA RESULT CLEANER")
    print("=" * 60)

    if not input_file.exists():

        print("\nERROR: Input CSV not found!")
        print("Expected path:")
        print(input_file)

        return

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

            if not platform or not url:
                continue

            clean = clean_url(url)

            results.append({
                "platform": platform,
                "title": title,
                "url": clean
            })

    print("\nResults before cleaning:")
    print(len(results))

    # Remove duplicate URLs
    unique_results = []

    seen_urls = set()

    for result in results:

        url = result["url"]

        if url in seen_urls:
            continue

        seen_urls.add(url)

        unique_results.append(result)

    print("\nResults after duplicate removal:")
    print(len(unique_results))

    # Count platforms
    platform_counts = {}

    for result in unique_results:

        platform = result["platform"]

        if platform not in platform_counts:
            platform_counts[platform] = 0

        platform_counts[platform] += 1

    print("\n" + "=" * 60)
    print("PLATFORM SUMMARY")
    print("=" * 60)

    for platform, count in sorted(
        platform_counts.items()
    ):

        print(
            f"{platform}: {count}"
        )

    # Save cleaned results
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
                "title",
                "url"
            ]
        )

        writer.writeheader()

        writer.writerows(
            unique_results
        )

    print("\n" + "=" * 60)
    print("CLEANING COMPLETE")
    print("=" * 60)

    print("\nClean results saved at:")
    print(output_file)


if __name__ == "__main__":

    input_file = (
        "../data/results/"
        "social_media_results.csv"
    )

    output_file = (
        "../data/results/"
        "clean_social_results.csv"
    )

    clean_results(
        input_file,
        output_file
    )