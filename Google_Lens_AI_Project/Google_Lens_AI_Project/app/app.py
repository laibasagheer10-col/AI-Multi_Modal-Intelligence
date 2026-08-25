import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import os
import subprocess
import threading
import shutil

# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(BASE_DIR, "src")
INPUT_DIR = os.path.join(BASE_DIR, "data", "input_images")

selected_image = ""

# ============================================================
# COLORS
# ============================================================

BG = "#F5F7FB"
CARD = "#FFFFFF"
TEXT = "#172033"
MUTED = "#6B7280"
ACCENT = "#4F46E5"
ACCENT_HOVER = "#4338CA"
SUCCESS = "#16A34A"
BORDER = "#E5E7EB"

# ============================================================
# HELPER
# ============================================================

def update_status(status, progress=None):
    root.after(
        0,
        lambda: status_label.config(text=status)
    )

    if progress is not None:
        root.after(
            0,
            lambda: progress_label.config(text=progress)
        )


# ============================================================
# SELECT IMAGE
# ============================================================

def select_image():

    global selected_image

    file_path = filedialog.askopenfilename(
        title="Select an Image",
        filetypes=[
            (
                "Image Files",
                "*.jpg *.jpeg *.png *.webp"
            ),
            ("All Files", "*.*")
        ]
    )

    if not file_path:
        return

    selected_image = file_path

    image_label.config(
        text=os.path.basename(file_path),
        fg=TEXT
    )

    status_label.config(
        text="Image selected ✓",
        fg=SUCCESS
    )

    progress_label.config(
        text="Ready to search this image."
    )


# ============================================================
# PREPARE IMAGE
# ============================================================

def prepare_image():

    global selected_image

    if not selected_image:
        return None

    os.makedirs(
        INPUT_DIR,
        exist_ok=True
    )

    # Remove old temporary search images
    for file in os.listdir(INPUT_DIR):

        if file.startswith("current_search_image."):

            old_file = os.path.join(
                INPUT_DIR,
                file
            )

            try:
                os.remove(old_file)
            except:
                pass

    extension = os.path.splitext(
        selected_image
    )[1].lower()

    destination = os.path.join(
        INPUT_DIR,
        "current_search_image" + extension
    )

    shutil.copy2(
        selected_image,
        destination
    )

    return destination


# ============================================================
# RUN SCRIPT
# ============================================================

def run_script(script_name, image_path=None):

    script_path = os.path.join(
        SRC_DIR,
        script_name
    )

    if not os.path.exists(script_path):

        raise FileNotFoundError(
            f"Script not found:\n{script_path}"
        )

    command = [
        "python",
        script_path
    ]

    # Pass selected image to Lens automation
    if (
        script_name == "lens_automation.py"
        and image_path
    ):

        command.append(
            image_path
        )

    result = subprocess.run(
        command,
        cwd=SRC_DIR,
        text=True,
        capture_output=True
    )

    if result.stdout:
        print(result.stdout)

    if result.returncode != 0:

        print(result.stderr)

        raise RuntimeError(
            f"{script_name} failed.\n\n"
            f"{result.stderr}"
        )


# ============================================================
# START SEARCH
# ============================================================

def start_search():

    global selected_image

    if not selected_image:

        messagebox.showwarning(
            "No Image Selected",
            "Please select an image first."
        )

        return

    search_button.config(
        state="disabled"
    )

    select_button.config(
        state="disabled"
    )

    report_button.config(
        state="disabled"
    )

    progress_bar.start(10)

    thread = threading.Thread(
        target=run_pipeline,
        daemon=True
    )

    thread.start()


# ============================================================
# SEARCH PIPELINE
# ============================================================

def run_pipeline():

    try:

        # ====================================================
        # STEP 1
        # ====================================================

        update_status(
            "Step 1/6: Preparing image...",
            "Copying selected image..."
        )

        image_path = prepare_image()

        if not image_path:

            raise RuntimeError(
                "Image preparation failed."
            )

        print("\nSelected image:")
        print(image_path)

        # ====================================================
        # STEP 2
        # ====================================================

        update_status(
            "Step 2/6: Searching with Google Lens...",
            "Opening Google Lens..."
        )

        run_script(
            "lens_automation.py",
            image_path
        )

        # ====================================================
        # STEP 3
        # ====================================================

        update_status(
            "Step 3/6: Extracting results...",
            "Reading Google Lens results..."
        )

        run_script(
            "result_extractor.py"
        )

        # ====================================================
        # STEP 4
        # ====================================================

        update_status(
            "Step 4/6: Filtering social media...",
            "Finding public social media results..."
        )

        run_script(
            "social_media_filter.py"
        )

        # ====================================================
        # STEP 5
        # ====================================================

        update_status(
            "Step 5/6: Cleaning results...",
            "Removing duplicate results..."
        )

        run_script(
            "social_media_cleaner.py"
        )

        # ====================================================
        # STEP 6
        # ====================================================

        update_status(
            "Step 6/6: Analyzing results...",
            "Preparing final report..."
        )

        run_script(
            "result_analyzer.py"
        )

        # ====================================================
        # FINAL VERIFICATION
        # ====================================================

        update_status(
            "Finalizing...",
            "Verifying result structure..."
        )

        run_script(
            "profile_verifier.py"
        )

        # ====================================================
        # SUCCESS
        # ====================================================

        update_status(
            "Search completed successfully ✓",
            "Your results are ready."
        )

        root.after(
            0,
            lambda: messagebox.showinfo(
                "Search Completed",
                "Google Lens search and social media "
                "result analysis completed successfully."
            )
        )

    except Exception as e:

        print("\nERROR:")
        print(e)

        update_status(
            "Search failed",
            str(e)
        )

        root.after(
            0,
            lambda: messagebox.showerror(
                "Search Error",
                str(e)
            )
        )

    finally:

        root.after(
            0,
            lambda: progress_bar.stop()
        )

        root.after(
            0,
            lambda: search_button.config(
                state="normal"
            )
        )

        root.after(
            0,
            lambda: select_button.config(
                state="normal"
            )
        )

        root.after(
            0,
            lambda: report_button.config(
                state="normal"
            )
        )


# ============================================================
# OPEN FINAL REPORT
# ============================================================

def open_report():

    report_path = os.path.join(
        BASE_DIR,
        "data",
        "results",
        "final",
        "final_social_report.csv"
    )

    if not os.path.exists(report_path):

        messagebox.showwarning(
            "Report Not Found",
            "Final report has not been generated yet."
        )

        return

    os.startfile(report_path)


# ============================================================
# MAIN WINDOW
# ============================================================

root = tk.Tk()

root.title(
    "Google Lens AI"
)

root.geometry(
    "850x650"
)

root.resizable(
    False,
    False
)

root.configure(
    bg=BG
)


# ============================================================
# STYLE
# ============================================================

style = ttk.Style()

try:
    style.theme_use("clam")
except:
    pass


# ============================================================
# HEADER
# ============================================================

header = tk.Frame(
    root,
    bg=TEXT,
    height=145
)

header.pack(
    fill="x"
)

header.pack_propagate(False)


title_label = tk.Label(
    header,
    text="GOOGLE LENS AI",
    font=("Segoe UI", 28, "bold"),
    bg=TEXT,
    fg="white"
)

title_label.pack(
    pady=(25, 2)
)


subtitle_label = tk.Label(
    header,
    text="Visual Search • Public Social Media Result Analyzer",
    font=("Segoe UI", 11),
    bg=TEXT,
    fg="#D1D5DB"
)

subtitle_label.pack()


# ============================================================
# MAIN CONTENT
# ============================================================

content = tk.Frame(
    root,
    bg=BG
)

content.pack(
    fill="both",
    expand=True,
    padx=45,
    pady=25
)


# ============================================================
# IMAGE CARD
# ============================================================

image_card = tk.Frame(
    content,
    bg=CARD,
    highlightbackground=BORDER,
    highlightthickness=1
)

image_card.pack(
    fill="x"
)


image_title = tk.Label(
    image_card,
    text="IMAGE SEARCH",
    font=("Segoe UI", 13, "bold"),
    bg=CARD,
    fg=TEXT
)

image_title.pack(
    anchor="w",
    padx=25,
    pady=(20, 5)
)


image_hint = tk.Label(
    image_card,
    text="Select any JPG, PNG, JPEG or WEBP image.",
    font=("Segoe UI", 10),
    bg=CARD,
    fg=MUTED
)

image_hint.pack(
    anchor="w",
    padx=25
)


# ============================================================
# IMAGE SELECT AREA
# ============================================================

select_area = tk.Frame(
    image_card,
    bg=CARD
)

select_area.pack(
    fill="x",
    padx=25,
    pady=20
)


select_button = tk.Button(
    select_area,
    text="  Select Image  ",
    font=("Segoe UI", 11, "bold"),
    bg=ACCENT,
    fg="white",
    activebackground=ACCENT_HOVER,
    activeforeground="white",
    relief="flat",
    cursor="hand2",
    padx=15,
    pady=10,
    command=select_image
)

select_button.pack(
    side="left"
)


image_label = tk.Label(
    select_area,
    text="No image selected",
    font=("Segoe UI", 10),
    bg=CARD,
    fg=MUTED,
    anchor="w"
)

image_label.pack(
    side="left",
    padx=20,
    fill="x",
    expand=True
)


# ============================================================
# SEARCH BUTTON
# ============================================================

search_button = tk.Button(
    content,
    text="SEARCH IMAGE",
    font=("Segoe UI", 14, "bold"),
    bg=TEXT,
    fg="white",
    activebackground="#273247",
    activeforeground="white",
    relief="flat",
    cursor="hand2",
    padx=40,
    pady=14,
    command=start_search
)

search_button.pack(
    pady=(25, 18)
)


# ============================================================
# STATUS CARD
# ============================================================

status_card = tk.Frame(
    content,
    bg=CARD,
    highlightbackground=BORDER,
    highlightthickness=1
)

status_card.pack(
    fill="x"
)


status_title = tk.Label(
    status_card,
    text="SEARCH STATUS",
    font=("Segoe UI", 11, "bold"),
    bg=CARD,
    fg=TEXT
)

status_title.pack(
    pady=(15, 3)
)


status_label = tk.Label(
    status_card,
    text="Ready",
    font=("Segoe UI", 12, "bold"),
    bg=CARD,
    fg=SUCCESS
)

status_label.pack()


progress_label = tk.Label(
    status_card,
    text="Select an image to begin.",
    font=("Segoe UI", 10),
    bg=CARD,
    fg=MUTED
)

progress_label.pack(
    pady=(3, 12)
)


# ============================================================
# PROGRESS BAR
# ============================================================

progress_bar = ttk.Progressbar(
    status_card,
    mode="indeterminate",
    length=500
)

progress_bar.pack(
    pady=(0, 15)
)


# ============================================================
# BOTTOM BUTTONS
# ============================================================

bottom_frame = tk.Frame(
    content,
    bg=BG
)

bottom_frame.pack(
    pady=18
)


report_button = tk.Button(
    bottom_frame,
    text="Open Final Report",
    font=("Segoe UI", 10, "bold"),
    bg="white",
    fg=TEXT,
    activebackground="#E5E7EB",
    relief="solid",
    bd=1,
    cursor="hand2",
    padx=20,
    pady=8,
    command=open_report
)

report_button.pack()


# ============================================================
# DISCLAIMER
# ============================================================

disclaimer = tk.Label(
    root,
    text=(
        "Results are public visually related search results "
        "and are not guaranteed identity matches."
    ),
    font=("Segoe UI", 9),
    bg=BG,
    fg=MUTED
)

disclaimer.pack(
    pady=(0, 12)
)


# ============================================================
# START APPLICATION
# ============================================================

root.mainloop()