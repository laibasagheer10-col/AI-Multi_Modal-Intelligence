from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np


def generate_ml_visualizations(
    results: list,
    problem_type: str,
    output_dir: Path,
    X_test: pd.DataFrame = None,
    y_test: pd.Series = None,
) -> dict:
    """
    Renders and saves ML evaluation figures:
    - Model comparison bar chart
    - Confusion matrix (classification)
    - Actual vs Predicted and Residuals plot (regression)
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_charts = {}

    if not results:
        return saved_charts

    clean_entries = []
    for r in results:
        entry = {k: v for k, v in r.items() if k not in ["pipeline", "eval_metrics"]}
        clean_entries.append(entry)
    results_df = pd.DataFrame(clean_entries)

    # 1. Model Comparison Bar Chart
    plt.figure(figsize=(9, 5))
    if problem_type.lower() == "classification":
        metric_col = "f1_score" if "f1_score" in results_df.columns else "accuracy"
        title_metric = "F1-Score" if metric_col == "f1_score" else "Accuracy"
    else:
        metric_col = "r2_score" if "r2_score" in results_df.columns else "mae"
        title_metric = "R² Score" if metric_col == "r2_score" else "MAE"

    if metric_col in results_df.columns:
        sns.barplot(data=results_df, x="model_name", y=metric_col, hue="model_name", legend=False, palette="viridis")
        plt.title(f"Model Comparison — {title_metric}", fontsize=12, fontweight="bold")
        plt.xlabel("Model", fontsize=10)
        plt.ylabel(title_metric, fontsize=10)
        plt.xticks(rotation=35, ha="right")
        plt.tight_layout()
        comp_path = output_dir / "model_comparison_bar.png"
        plt.savefig(comp_path, dpi=300)
        plt.close()
        saved_charts["model_comparison_bar"] = str(comp_path)

    # 2. Detailed Plot for Best Model
    best_item = results[0]
    best_pipe = best_item.get("pipeline")

    if problem_type.lower() == "classification" and "confusion_matrix" in best_item.get("eval_metrics", {}):
        cm = np.array(best_item["eval_metrics"]["confusion_matrix"])
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.title(f"Confusion Matrix — Best Model ({best_item['model_name']})", fontsize=12, fontweight="bold")
        plt.xlabel("Predicted Label", fontsize=10)
        plt.ylabel("True Label", fontsize=10)
        plt.tight_layout()
        cm_path = output_dir / "confusion_matrix.png"
        plt.savefig(cm_path, dpi=300)
        plt.close()
        saved_charts["confusion_matrix"] = str(cm_path)

    elif problem_type.lower() == "regression" and X_test is not None and y_test is not None and best_pipe is not None:
        try:
            y_pred = best_pipe.predict(X_test)
            # Actual vs Predicted
            plt.figure(figsize=(6, 5))
            plt.scatter(y_test, y_pred, alpha=0.6, color="#4F46E5", edgecolors="k")
            min_val = min(float(np.min(y_test)), float(np.min(y_pred)))
            max_val = max(float(np.max(y_test)), float(np.max(y_pred)))
            plt.plot([min_val, max_val], [min_val, max_val], "r--", lw=2, label="Ideal")
            plt.title(f"Actual vs Predicted — {best_item['model_name']}", fontsize=12, fontweight="bold")
            plt.xlabel("Actual Value", fontsize=10)
            plt.ylabel("Predicted Value", fontsize=10)
            plt.legend()
            plt.tight_layout()
            act_path = output_dir / "actual_vs_predicted.png"
            plt.savefig(act_path, dpi=300)
            plt.close()
            saved_charts["actual_vs_predicted"] = str(act_path)

            # Residuals Plot
            residuals = np.array(y_test) - np.array(y_pred)
            plt.figure(figsize=(6, 5))
            plt.scatter(y_pred, residuals, alpha=0.6, color="#10B981", edgecolors="k")
            plt.axhline(0, color="red", linestyle="--", lw=2)
            plt.title(f"Residuals Plot — {best_item['model_name']}", fontsize=12, fontweight="bold")
            plt.xlabel("Predicted Value", fontsize=10)
            plt.ylabel("Residuals (Actual - Predicted)", fontsize=10)
            plt.tight_layout()
            res_path = output_dir / "residuals_plot.png"
            plt.savefig(res_path, dpi=300)
            plt.close()
            saved_charts["residuals_plot"] = str(res_path)
        except Exception:
            pass

    return saved_charts
