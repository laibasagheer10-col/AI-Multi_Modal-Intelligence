from pathlib import Path
import csv
from collections import Counter


def analyze_results(csv_file):

    csv_file = Path(csv_file).resolve()

    print("\n" + "=" * 60)
    print("SOCIAL MEDIA RESULT ANALYZER")
    print("=" * 60)

    if not csv_file.exists():
        print("\nERROR: CSV file not found!")
        print("Expected path:")
        print(csv_file)
        return []

    print("\nInput CSV found:")
    print(csv_file)

    results = []

    # Read CSV
    with open(
        csv_file,
        "r",
        encoding="utf-8",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            platform = row.get("platform", "").strip()
            title = row.get("title", "").strip()
            url = row.get("url", "").strip()

            if not url:
                continue

            results.append({
                "platform": platform,
                "title": title,
                "url": url
            })

    print("\nTotal results loaded:", len(results))

    # --------------------------------------------------
    # PLATFORM COUNTS
    # --------------------------------------------------

    platform_counts = Counter()

    for result in results:
        platform_counts[result["platform"]] += 1

    print("\nPLATFORM SUMMARY")
    print("=" * 60)

    for platform, count in platform_counts.most_common():

        print(
            f"{platform}: {count}"
        )

    # --------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------

    print("\nPOSSIBLE SOCIAL MEDIA MATCHES")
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
            "Title:",
            result["title"]
        )

        print(
            "URL:",
            result["url"]
        )

    return results


def save_analysis(results, output_file):

    output_file = Path(
        output_file
    ).resolve()

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------
    # SAVE FINAL REPORT
    # --------------------------------------------------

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

        writer.writerows(results)

    print("\n" + "=" * 60)
    print("FINAL ANALYSIS SAVED")
    print("=" * 60)

    print("\nFile:")
    print(output_file)


# ------------------------------------------------------
# MAIN
# ------------------------------------------------------

if __name__ == "__main__":

    input_file = (
        "../data/results/"
        "clean_social_results.csv"
    )

    output_file = (
        "../data/results/"
        "final/"
        "final_social_report.csv"
    )

    results = analyze_results(
        input_file
    )

    if results:

        save_analysis(
            results,
            output_file
        )

    else:

        print(
            "\nNo results available for analysis."
        )