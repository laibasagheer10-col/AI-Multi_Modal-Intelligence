import os
import sys
import csv
import random
from pathlib import Path
from datasets import load_dataset

# Ensure UTF-8 output encoding for Windows console
import io
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    except Exception:
        pass

# Ensure reproducibility
random.seed(42)

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

DATA_DIR = BASE_DIR / "data" / "chart_galaxy"
RAW_DIR = DATA_DIR / "raw"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "validation"
TEST_DIR = DATA_DIR / "test"

# Create directories
for d in [RAW_DIR, TRAIN_DIR, VAL_DIR, TEST_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Select 5 classes based on audit frequency
SELECTED_CLASSES = [
    "alluvial_diagram_plain_chart_01",
    "alluvial_diagram_01_dark",
    "bump_chart_09",
    "bump_chart_13",
    "horizontal_group_bar_chart_03"
]

# Create subclass directories
for sc in SELECTED_CLASSES:
    (TRAIN_DIR / sc).mkdir(parents=True, exist_ok=True)
    (VAL_DIR / sc).mkdir(parents=True, exist_ok=True)
    (TEST_DIR / sc).mkdir(parents=True, exist_ok=True)

def prepare_dataset(samples_per_class=1000):
    print("====================================")
    print("    CHARTGALAXY DATASET PREPARATION ")
    print("====================================\n")
    
    print(f"Selected classes: {SELECTED_CLASSES}")
    print(f"Target: {samples_per_class} images per class (Total: {samples_per_class * len(SELECTED_CLASSES)})")
    
    print("Loading streaming dataset...")
    try:
        dataset = load_dataset("ChartGalaxy/ChartGalaxy", streaming=True)
        data_stream = dataset['preview']
    except Exception as e:
        print(f"Error loading streaming dataset: {e}")
        sys.exit(1)
        
    collected = {sc: [] for sc in SELECTED_CLASSES}
    total_needed = samples_per_class * len(SELECTED_CLASSES)
    total_collected = 0
    scanned = 0
    
    print("Streaming and collecting samples...")
    for sample in data_stream:
        scanned += 1
        c_type = sample.get("chart_type")
        if c_type in SELECTED_CLASSES:
            if len(collected[c_type]) < samples_per_class:
                collected[c_type].append(sample)
                total_collected += 1
                if total_collected % 100 == 0 or total_collected == total_needed:
                    print(f"  Collected {total_collected}/{total_needed} images...")
                if total_collected >= total_needed:
                    break
        if scanned % 5000 == 0:
            print(f"  Scanned {scanned} samples. Current collection counts:")
            for sc, lst in collected.items():
                print(f"    - {sc}: {len(lst)}")
                
    print("\nCollection complete.")
    for sc, lst in collected.items():
        print(f"  - {sc}: {len(lst)} samples collected")
        
    # Split and save the images
    print("\nSplitting and saving images...")
    metadata_records = []
    
    for c_type, samples in collected.items():
        # Shuffle samples deterministically using class-specific seed for reproducibility
        rng = random.Random(42)
        rng.shuffle(samples)
        
        n_samples = len(samples)
        n_train = int(n_samples * 0.70)
        n_val = int(n_samples * 0.15)
        # test gets the rest to prevent rounding issues
        
        for idx, sample in enumerate(samples):
            if idx < n_train:
                split = "train"
                split_dir = TRAIN_DIR / c_type
            elif idx < n_train + n_val:
                split = "validation"
                split_dir = VAL_DIR / c_type
            else:
                split = "test"
                split_dir = TEST_DIR / c_type
                
            chart_id = sample.get("chart_id")
            chart_var = sample.get("chart_variation")
            data_source = sample.get("data_source")
            img = sample.get("image")
            
            # Filename based on chart_id
            filename = f"{chart_id}.png"
            filepath = split_dir / filename
            
            # Save image
            try:
                img.save(filepath, format="PNG")
            except Exception as e:
                print(f"Error saving image {filepath}: {e}")
                continue
                
            # Relpath from project root for metadata
            rel_filepath = filepath.relative_to(BASE_DIR).as_posix()
            
            metadata_records.append({
                "filepath": rel_filepath,
                "chart_id": chart_id,
                "chart_type": c_type,
                "chart_variation": chart_var,
                "data_source": data_source,
                "split": split
            })
            
    # Write metadata.csv
    metadata_csv_path = DATA_DIR / "metadata.csv"
    with open(metadata_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filepath", "chart_id", "chart_type", "chart_variation", "data_source", "split"])
        writer.writeheader()
        writer.writerows(metadata_records)
        
    print(f"\nMetadata CSV saved to: {metadata_csv_path}")
    print(f"Total records in metadata: {len(metadata_records)}")
    print("Dataset preparation successfully completed.")

if __name__ == "__main__":
    prepare_dataset(samples_per_class=1000)
