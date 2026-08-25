from playwright.sync_api import sync_playwright
from pathlib import Path
import time
import sys


# ==========================================================
# GOOGLE LENS IMAGE SEARCH
# ==========================================================

def search_image(image_path, headless=False, interactive=True):

    # ------------------------------------------------------
    # 1. IMAGE PATH
    # ------------------------------------------------------

    image_path = Path(image_path).resolve()

    if not image_path.exists():

        print("\nERROR: Image not found!")
        print("Path:", image_path)

        return False

    print("\n" + "=" * 60)
    print("GOOGLE LENS IMAGE SEARCH")
    print("=" * 60)

    print("\nImage found:")
    print(image_path)

    # ------------------------------------------------------
    # 2. RESULT FOLDER
    # ------------------------------------------------------

    project_root = (
        Path(__file__).resolve().parent.parent
    )

    results_folder = (
        project_root /
        "data" /
        "results"
    )

    results_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    html_file = (
        results_folder /
        "lens_result.html"
    )

    screenshot_file = (
        results_folder /
        "lens_result.png"
    )

    # ------------------------------------------------------
    # 3. START PLAYWRIGHT
    # ------------------------------------------------------

    with sync_playwright() as p:

        print(f"\nLaunching Chromium (headless={headless})...")

        browser = p.chromium.launch(
            headless=headless
        )

        page = browser.new_page(
            viewport={
                "width": 1400,
                "height": 900
            }
        )

        # --------------------------------------------------
        # 4. OPEN GOOGLE IMAGES
        # --------------------------------------------------

        print("\nOpening Google Images...")

        page.goto(
            "https://images.google.com/",
            wait_until="domcontentloaded",
            timeout=60000
        )

        print("Google Images loaded.")

        page.wait_for_timeout(3000)

        # --------------------------------------------------
        # 5. FIND GOOGLE LENS BUTTON
        # --------------------------------------------------

        print(
            "\nLooking for Google Lens button..."
        )

        lens_button = page.locator(
            '[aria-label*="Search by image" i], '
            '[title*="Search by image" i]'
        )

        count = lens_button.count()

        print(
            "Lens button count:",
            count
        )

        if count == 0:

            print(
                "\nERROR: Google Lens button "
                "not found!"
            )

            page.screenshot(
                path=str(
                    results_folder /
                    "lens_button_error.png"
                ),
                full_page=True
            )

            browser.close()

            return False

        print(
            "Google Lens button found!"
        )

        # --------------------------------------------------
        # 6. CLICK LENS
        # --------------------------------------------------

        lens_button.first.click()

        print(
            "Google Lens upload popup opened."
        )

        page.wait_for_timeout(2000)

        # --------------------------------------------------
        # 7. FIND FILE INPUT
        # --------------------------------------------------

        print(
            "\nLooking for upload input..."
        )

        file_input = page.locator(
            'input[type="file"]'
        )

        input_count = file_input.count()

        print(
            "File input count:",
            input_count
        )

        if input_count == 0:

            print(
                "\nERROR: Upload input "
                "not found!"
            )

            page.screenshot(
                path=str(
                    results_folder /
                    "upload_input_error.png"
                ),
                full_page=True
            )

            browser.close()

            return False

        # --------------------------------------------------
        # 8. UPLOAD SELECTED IMAGE
        # --------------------------------------------------

        print(
            "\nUploading selected image..."
        )

        print(
            "Image:",
            image_path.name
        )

        file_input.first.set_input_files(
            str(image_path)
        )

        print(
            "Image uploaded successfully!"
        )

        # --------------------------------------------------
        # 9. WAIT FOR GOOGLE LENS
        # --------------------------------------------------

        print(
            "\nWaiting for Google Lens "
            "response..."
        )

        time.sleep(8)

        # --------------------------------------------------
        # 10. CURRENT PAGE INFORMATION
        # --------------------------------------------------

        print(
            "\nCurrent URL:"
        )

        print(
            page.url
        )

        print(
            "\nCurrent title:"
        )

        print(
            page.title()
        )

        # --------------------------------------------------
        # 11. CHECK CAPTCHA / BLOCK
        # --------------------------------------------------

        current_url = (
            page.url.lower()
        )

        try:

            page_text = (
                page.locator("body")
                .inner_text()
                .lower()
            )

        except:

            page_text = ""

        blocked = (
            "sorry" in current_url
            or
            "unusual traffic" in page_text
            or
            "captcha" in page_text
            or
            "i'm not a robot" in page_text
        )

        if blocked:

            print(
                "\n" + "=" * 60
            )

            print(
                "GOOGLE CAPTCHA / BLOCK DETECTED"
            )

            print(
                "=" * 60
            )

            print(
                "\nGoogle requires manual "
                "verification."
            )

            print(
                "Complete the verification "
                "in the browser if shown."
            )

            if interactive and hasattr(sys.stdin, "isatty") and sys.stdin.isatty():
                try:
                    input(
                        "\nAfter completing verification, "
                        "press ENTER to continue..."
                    )
                except (EOFError, OSError):
                    pass

            page.wait_for_timeout(
                5000
            )

        else:

            print(
                "\nNo obvious CAPTCHA detected."
            )

        # --------------------------------------------------
        # 12. SAVE HTML
        # --------------------------------------------------

        print(
            "\nSaving current result page..."
        )

        html = page.content()

        html_file.write_text(
            html,
            encoding="utf-8"
        )

        print(
            "HTML saved successfully:"
        )

        print(
            html_file
        )

        # --------------------------------------------------
        # 13. SAVE SCREENSHOT
        # --------------------------------------------------

        page.screenshot(
            path=str(
                screenshot_file
            ),
            full_page=True
        )

        print(
            "\nScreenshot saved:"
        )

        print(
            screenshot_file
        )

        # --------------------------------------------------
        # 14. FINAL URL
        # --------------------------------------------------

        print(
            "\nFinal URL:"
        )

        print(
            page.url
        )

        # --------------------------------------------------
        # 15. KEEP BROWSER OPEN
        # --------------------------------------------------

        if interactive and hasattr(sys.stdin, "isatty") and sys.stdin.isatty():
            try:
                input(
                    "\nPress ENTER to close browser..."
                )
            except (EOFError, OSError):
                pass

        browser.close()

        print(
            "\nBrowser closed."
        )

        return True


# ==========================================================
# MAIN
# ==========================================================

if __name__ == "__main__":

    # ------------------------------------------------------
    # CHECK COMMAND LINE IMAGE
    # ------------------------------------------------------

    if len(sys.argv) < 2:

        print(
            "\nERROR: No image selected!"
        )

        print(
            "\nUsage:"
        )

        print(
            "python lens_automation.py "
            "<image_path>"
        )

        print(
            "\nExample:"
        )

        print(
            "python lens_automation.py "
            "../data/input_images/bilal.jpg"
        )

        sys.exit(1)

    # ------------------------------------------------------
    # GET IMAGE PATH FROM APP
    # ------------------------------------------------------

    selected_image = sys.argv[1]

    print(
        "\nImage received from application:"
    )

    print(
        selected_image
    )

    # ------------------------------------------------------
    # START SEARCH
    # ------------------------------------------------------

    success = search_image(
        selected_image
    )

    # ------------------------------------------------------
    # EXIT STATUS
    # ------------------------------------------------------

    if success:

        print(
            "\nGoogle Lens search completed."
        )

        sys.exit(0)

    else:

        print(
            "\nGoogle Lens search failed."
        )

        sys.exit(1)