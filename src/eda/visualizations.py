from pathlib import Path
import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend for headless figure generation
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def generate_all_visualizations(df: pd.DataFrame, output_dir: Path) -> dict:
    """
    Generate and save all 6 required EDA charts:
    1. Line Chart
    2. Bar Chart
    3. Histogram
    4. Scatter Plot
    5. Box Plot
    6. Correlation Heatmap
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_charts = {}

    # Prepare temporary features for charts safely
    plot_df = df.copy()
    for col in ["title", "post_text", "score", "subreddit", "author"]:
        if col not in plot_df.columns:
            plot_df[col] = "" if col != "score" else 0

    plot_df["title_length"] = plot_df["title"].fillna("").astype(str).str.len()
    plot_df["post_text_length"] = plot_df["post_text"].fillna("").astype(str).str.len()
    plot_df["score"] = pd.to_numeric(plot_df["score"], errors="coerce").fillna(0)

    # Styling settings
    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams.update({"font.size": 10, "figure.autolayout": True})

    # 1. Line Chart: Post Scores by Index / Post Sequence
    plt.figure(figsize=(8, 4.5))
    if not plot_df.empty:
        plt.plot(plot_df.index, plot_df["score"], marker="o", color="#2b5c8f", linewidth=2, label="Post Score")
    plt.title("Line Chart: Post Score per Post Entry", fontsize=12, fontweight="bold")
    plt.xlabel("Post Index Sequence", fontsize=10)
    plt.ylabel("Score / Upvotes", fontsize=10)
    plt.legend(loc="upper right")
    line_path = output_dir / "line_chart.png"
    plt.savefig(line_path, dpi=300)
    plt.close()
    saved_charts["line_chart"] = str(line_path)

    # 2. Bar Chart: Post Distribution by Subreddit (or Top Authors if 1 Subreddit)
    plt.figure(figsize=(8, 4.5))
    sub_counts = plot_df["subreddit"].value_counts().head(10)
    if len(sub_counts) <= 1:
        sub_counts = plot_df["author"].value_counts().head(10)
        xlabel_text = "Author"
        title_text = "Bar Chart: Top Authors by Post Count"
    else:
        xlabel_text = "Subreddit"
        title_text = "Bar Chart: Post Distribution by Subreddit"

    if not sub_counts.empty:
        sns.barplot(x=sub_counts.index, y=sub_counts.values, hue=sub_counts.index, legend=False, palette="Blues_r")
    plt.title(title_text, fontsize=12, fontweight="bold")
    plt.xlabel(xlabel_text, fontsize=10)
    plt.ylabel("Post Count", fontsize=10)
    plt.xticks(rotation=30, ha="right")
    bar_path = output_dir / "bar_chart.png"
    plt.savefig(bar_path, dpi=300)
    plt.close()
    saved_charts["bar_chart"] = str(bar_path)

    # 3. Histogram: Distribution of Post Text Length
    plt.figure(figsize=(8, 4.5))
    if not plot_df.empty and plot_df["post_text_length"].sum() >= 0:
        sns.histplot(plot_df["post_text_length"], bins=15, kde=True, color="#38b000")
    plt.title("Histogram: Distribution of Post Text Character Length", fontsize=12, fontweight="bold")
    plt.xlabel("Character Length", fontsize=10)
    plt.ylabel("Frequency", fontsize=10)
    hist_path = output_dir / "histogram.png"
    plt.savefig(hist_path, dpi=300)
    plt.close()
    saved_charts["histogram"] = str(hist_path)

    # 4. Scatter Plot: Title Length vs. Post Text Length
    plt.figure(figsize=(8, 4.5))
    if not plot_df.empty:
        sns.scatterplot(
            data=plot_df,
            x="title_length",
            y="post_text_length",
            hue="score",
            size="score",
            palette="viridis",
            sizes=(40, 200),
        )
    plt.title("Scatter Plot: Title Length vs. Post Text Length", fontsize=12, fontweight="bold")
    plt.xlabel("Title Character Length", fontsize=10)
    plt.ylabel("Post Text Character Length", fontsize=10)
    scatter_path = output_dir / "scatter_plot.png"
    plt.savefig(scatter_path, dpi=300)
    plt.close()
    saved_charts["scatter_plot"] = str(scatter_path)

    # 5. Box Plot: Post Text Length Outlier Boxplot
    plt.figure(figsize=(8, 4.5))
    if not plot_df.empty:
        sns.boxplot(data=plot_df, x="post_text_length", orient="h", color="#e76f51")
    plt.title("Box Plot: Post Text Character Length (Outlier Detection)", fontsize=12, fontweight="bold")
    plt.xlabel("Post Text Length", fontsize=10)
    box_path = output_dir / "box_plot.png"
    plt.savefig(box_path, dpi=300)
    plt.close()
    saved_charts["box_plot"] = str(box_path)

    # 6. Correlation Heatmap: Numerical Features Matrix
    num_df = plot_df[["score", "title_length", "post_text_length"]].dropna()
    plt.figure(figsize=(7, 5))
    corr = num_df.corr(method="pearson").fillna(0.0)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, linewidths=1)
    plt.title("Correlation Heatmap: Numerical Features", fontsize=12, fontweight="bold")
    heatmap_path = output_dir / "correlation_heatmap.png"
    plt.savefig(heatmap_path, dpi=300)
    plt.close()
    saved_charts["correlation_heatmap"] = str(heatmap_path)

    return saved_charts
