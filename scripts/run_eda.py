import sys
import io
from pathlib import Path

# Ensure UTF-8 output encoding for Windows console (handles emojis & special characters safely)
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    except Exception:
        pass
if sys.stderr.encoding != 'utf-8':
    try:
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    except Exception:
        pass

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

import pandas as pd
from src.data_loader.loader import load_reddit_data
from src.eda.overview import get_dataset_overview, analyze_missing_values, analyze_duplicates
from src.eda.statistics import get_numerical_statistics, get_categorical_analysis, get_text_analysis
from src.eda.outliers import analyze_outliers
from src.eda.correlation import get_correlation_matrix
from src.eda.visualizations import generate_all_visualizations

REPORTS_DIR = BASE_DIR / "reports" / "eda"
FIGURES_DIR = REPORTS_DIR / "figures"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def run_eda():
    print("====================================")
    print("      REDDIT EDA & VISUALIZATION    ")
    print("====================================\n")

    # 1. Load Processed Dataset
    print("1. Loading Processed Dataset...")
    df = load_reddit_data()
    print(f"   Loaded dataset with shape: {df.shape}")

    # 2. Dataset Overview
    print("\n2. Dataset Overview...")
    overview = get_dataset_overview(df)
    print(f"   Rows: {overview['rows']}")
    print(f"   Columns ({overview['columns_count']}): {overview['columns']}")
    print(f"   Memory Usage: {overview['memory_usage']} bytes")

    # 3. Missing Value Analysis
    print("\n3. Missing Value Analysis...")
    missing_df = analyze_missing_values(df)
    print(missing_df.to_string(index=False))
    missing_df.to_csv(REPORTS_DIR / "missing_values.csv", index=False)

    # 4. Duplicate Analysis
    print("\n4. Duplicate Analysis...")
    dup_res = analyze_duplicates(df)
    print(f"   Total Duplicates: {dup_res['total_duplicates']} ({dup_res['duplicate_percentage']}%)")

    # 5. Text & Feature Enhancement for Statistics
    text_df, text_summary = get_text_analysis(df)
    print("\n5. Basic Text Analysis...")
    print(f"   Avg Title Length: {text_summary['avg_title_length']} chars")
    print(f"   Avg Post Text Length: {text_summary['avg_post_text_length']} chars")
    print(f"   Top Words: {text_summary['top_frequent_words']}")

    # 6. Numerical Statistics
    print("\n6. Numerical Statistics...")
    num_stats = get_numerical_statistics(text_df)
    if not num_stats.empty:
        print(num_stats.to_string())
        num_stats.to_csv(REPORTS_DIR / "numerical_statistics.csv")

    # 7. Outlier Analysis
    print("\n7. Outlier Analysis...")
    outlier_df, outlier_summary = analyze_outliers(text_df)
    if not outlier_df.empty:
        print(outlier_df.to_string())
        outlier_df.to_csv(REPORTS_DIR / "outlier_summary.csv")

    # 8. Categorical Analysis
    print("\n8. Categorical Column Analysis...")
    cat_summary = get_categorical_analysis(df)
    for col, data in cat_summary.items():
        top_items = {str(k)[:50]: v for k, v in data["top_categories"].items()}
        print(f"   [{col}] Unique Values: {data['unique_count']} | Top: {top_items}")

    # 9. Correlation Matrix
    print("\n9. Correlation Matrix...")
    corr_df = get_correlation_matrix(text_df)
    if not corr_df.empty:
        print(corr_df.to_string())
        corr_df.to_csv(REPORTS_DIR / "correlation_matrix.csv")

    # 10. Generate Visualizations
    print("\n10. Generating Visualizations...")
    charts = generate_all_visualizations(df, FIGURES_DIR)
    for chart_name, path in charts.items():
        print(f"    - {chart_name}: {path}")

    # 11. Generate EDA Insights
    insights_content = f"""EDA INSIGHTS REPORT
------------------------------------
1. Total clean records analyzed: {overview['rows']} rows across {overview['columns_count']} columns.
2. Dataset memory footprint: {overview['memory_usage']} bytes.
3. Duplicates detected: {dup_res['total_duplicates']} ({dup_res['duplicate_percentage']}%).
4. Average Title Character Length: {text_summary['avg_title_length']} characters.
5. Average Post Text Character Length: {text_summary['avg_post_text_length']} characters.
6. Top Frequent Words in dataset: {list(text_summary['top_frequent_words'].keys())[:5]}.
7. Visualizations successfully generated: Line chart, Bar chart, Histogram, Scatter plot, Box plot, Correlation heatmap.
"""
    insights_path = REPORTS_DIR / "insights.txt"
    insights_path.write_text(insights_content, encoding="utf-8")
    print(f"\n11. EDA Insights written to: {insights_path}")

    print("\n====================================")
    print("EDA Pipeline completed successfully.")
    print("====================================")


if __name__ == "__main__":
    run_eda()
