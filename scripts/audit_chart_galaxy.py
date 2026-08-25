import os
import sys
import csv
from pathlib import Path
from collections import Counter
from datasets import load_dataset
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Ensure UTF-8 output encoding for Windows console
import io
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    except Exception:
        pass

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

REPORTS_DIR = BASE_DIR / "reports" / "chart_analysis"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

def audit_dataset(sample_limit=2000):
    print("====================================")
    print("      CHARTGALAXY DATASET AUDIT     ")
    print("====================================\n")
    
    print("Loading ChartGalaxy dataset in streaming mode...")
    try:
        dataset = load_dataset("ChartGalaxy/ChartGalaxy", streaming=True)
        # We know from test_hf that 'preview' split is available
        split_name = 'preview'
        data_stream = dataset[split_name]
    except Exception as e:
        print(f"Error loading streaming dataset: {e}")
        sys.exit(1)
        
    print(f"Auditing first {sample_limit} samples...")
    
    chart_types = Counter()
    chart_variations = Counter()
    columns = set()
    missing_values = Counter()
    chart_ids = []
    image_sizes = []
    
    inspected_count = 0
    
    for sample in data_stream:
        inspected_count += 1
        if inspected_count == 1:
            columns.update(sample.keys())
            
        # Check columns
        for col in columns:
            if col not in sample or sample[col] is None or sample[col] == "":
                missing_values[col] += 1
                
        c_type = sample.get("chart_type", "unknown")
        c_var = sample.get("chart_variation", "unknown")
        c_id = sample.get("chart_id", "unknown")
        
        chart_types[c_type] += 1
        chart_variations[c_var] += 1
        chart_ids.append(c_id)
        
        # Check image field
        img = sample.get("image")
        if img:
            image_sizes.append(img.size) # width, height
            
        if inspected_count % 200 == 0:
            print(f"  Inspected {inspected_count} samples...")
            
        if inspected_count >= sample_limit:
            break
            
    print(f"\nAudit complete. Total samples inspected: {inspected_count}")
    
    # Calculate duplicates
    unique_ids = set(chart_ids)
    duplicate_ids_count = len(chart_ids) - len(unique_ids)
    
    # Summary of image sizes
    avg_width = np.mean([s[0] for s in image_sizes]) if image_sizes else 0
    avg_height = np.mean([s[1] for s in image_sizes]) if image_sizes else 0
    
    print("\n--- RESULTS ---")
    print(f"Columns: {list(columns)}")
    print(f"Unique Chart IDs: {len(unique_ids)}")
    print(f"Duplicate Chart IDs: {duplicate_ids_count}")
    print(f"Average Image Size: {avg_width:.1f}x{avg_height:.1f}")
    
    print("\nChart Type Frequencies:")
    for ct, freq in chart_types.most_common():
        print(f"  - {ct}: {freq}")
        
    # Save CSV distribution
    csv_path = REPORTS_DIR / "chart_type_distribution.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["chart_type", "frequency"])
        for ct, freq in chart_types.most_common():
            writer.writerow([ct, freq])
    print(f"\nSaved distribution CSV to: {csv_path}")
    
    # Save Bar Plot PNG
    plt.figure(figsize=(10, 6))
    types, counts = zip(*chart_types.most_common()) if chart_types else ([], [])
    sns.barplot(x=list(counts), y=list(types), hue=list(types), palette="viridis", legend=False)
    plt.title(f"Chart Type Distribution (Sample of {inspected_count})", fontsize=14, fontweight="bold")
    plt.xlabel("Sample Count")
    plt.ylabel("Chart Type")
    plt.tight_layout()
    png_path = REPORTS_DIR / "chart_type_distribution.png"
    plt.savefig(png_path, dpi=200)
    plt.close()
    print(f"Saved distribution plot to: {png_path}")
    
    # Save Markdown Audit Report
    md_path = REPORTS_DIR / "chart_galaxy_audit.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# ChartGalaxy Dataset Audit Report\n\n")
        f.write(f"- **Strategy**: Sampled stream audit (Limit: {sample_limit})\n")
        f.write(f"- **Total Inspected**: {inspected_count} samples\n")
        f.write(f"- **Columns Found**: `{list(columns)}`\n")
        f.write(f"- **Average Image Size**: {avg_width:.1f}x{avg_height:.1f}\n")
        f.write(f"- **Duplicate Chart IDs**: {duplicate_ids_count} / {len(chart_ids)}\n\n")
        
        f.write("## Missing Values per Column\n")
        for col in columns:
            f.write(f"- `{col}`: {missing_values[col]} missing\n")
        f.write("\n")
        
        f.write("## Chart Type Frequency\n")
        f.write("| Chart Type | Count | Percentage |\n")
        f.write("| --- | --- | --- |\n")
        for ct, freq in chart_types.most_common():
            pct = (freq / inspected_count) * 100
            f.write(f"| {ct} | {freq} | {pct:.1f}% |\n")
            
        f.write("\n## Chart Variation Frequency (Top 10)\n")
        f.write("| Variation | Count |\n")
        f.write("| --- | --- |\n")
        for cv, freq in chart_variations.most_common(10):
            f.write(f"| {cv} | {freq} |\n")
            
    print(f"Saved markdown report to: {md_path}")
    
if __name__ == "__main__":
    # Audit 1000 samples for speed and safety
    audit_dataset(sample_limit=1000)
