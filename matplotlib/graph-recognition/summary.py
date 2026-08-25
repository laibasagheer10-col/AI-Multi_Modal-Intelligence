import numpy as np
import logging
from typing import List, Dict, Any

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("SummaryGenerator")

class SummaryGenerator:
    """
    Analyzes extracted values from a graph to identify trends,
    minimum/maximum data points, and generates structured natural language summaries.
    """
    def __init__(self):
        pass

    def generate_report(self, graph_type: str, ocr_results: Dict[str, Any], 
                        extracted_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generates a comprehensive summary report from the graph recognition steps.
        """
        logger.info("Generating graph summary report")
        
        data_points = extracted_data.get("data_points", [])
        
        # 1. Title & Labels
        title = ocr_results.get("title", "Untitled Graph")
        x_label = ocr_results.get("x_axis_label", "X-axis")
        y_label = ocr_results.get("y_axis_label", "Y-axis")
        legends = ocr_results.get("legends", [])
        
        # Clean defaults
        if not title: title = "Untitled Graph"
        if not x_label: x_label = "X-axis"
        if not y_label: y_label = "Y-axis"

        # 2. Compute Statistics (High/Low/Average)
        highest_val = None
        lowest_val = None
        average_val = None
        highest_label = None
        lowest_label = None
        
        if data_points:
            values = [dp["value"] for dp in data_points]
            labels = [dp["label"] for dp in data_points]
            
            max_idx = np.argmax(values)
            min_idx = np.argmin(values)
            
            highest_val = float(values[max_idx])
            highest_label = str(labels[max_idx])
            
            lowest_val = float(values[min_idx])
            lowest_label = str(labels[min_idx])
            
            average_val = float(np.mean(values))

        # 3. Analyze Trend
        trend = self._analyze_trend(graph_type, data_points)

        # 4. Generate Natural Language Summary
        nl_summary = self._generate_natural_language_summary(
            graph_type, title, x_label, y_label, data_points, 
            highest_val, highest_label, lowest_val, lowest_label, trend, legends
        )

        # 5. Generate Markdown Report
        markdown_report = self._generate_markdown_report(
            graph_type, title, x_label, y_label, legends, data_points,
            highest_val, highest_label, lowest_val, lowest_label, trend, nl_summary
        )

        return {
            "graph_type": graph_type,
            "title": title,
            "x_axis_label": x_label,
            "y_axis_label": y_label,
            "legends": legends,
            "highest_value": highest_val,
            "highest_label": highest_label,
            "lowest_value": lowest_val,
            "lowest_label": lowest_label,
            "average_value": round(average_val, 2) if average_val is not None else None,
            "trend": trend,
            "natural_language_summary": nl_summary,
            "markdown_report": markdown_report
        }

    def _analyze_trend(self, graph_type: str, data_points: List[Dict[str, Any]]) -> str:
        """
        Determines the mathematical direction/trend of the graph values.
        """
        if graph_type == "Pie Chart":
            return "N/A (Pie charts represent static part-to-whole compositions)"
            
        if len(data_points) < 2:
            return "Inconclusive (Requires at least 2 data points)"

        values = [dp["value"] for dp in data_points]
        n = len(values)
        
        # Compute differences between sequential values
        diffs = np.diff(values)
        positive_diffs = np.sum(diffs > 0)
        negative_diffs = np.sum(diffs < 0)
        
        # Calculate regression slope to see general direction
        x_indices = np.arange(n)
        slope = np.polyfit(x_indices, values, 1)[0]
        
        # Normalize slope relative to average magnitude
        mean_val = np.mean(np.abs(values))
        if mean_val == 0:
            mean_val = 1.0
        norm_slope = slope / mean_val
        
        # Rules for trends
        if norm_slope > 0.05 and positive_diffs > n * 0.55:
            return "Increasing"
        elif norm_slope < -0.05 and negative_diffs > n * 0.55:
            return "Decreasing"
        elif abs(norm_slope) <= 0.03:
            return "Constant"
        else:
            return "Fluctuating"

    def _generate_natural_language_summary(self, graph_type: str, title: str, x_label: str, y_label: str,
                                          data_points: List[Dict[str, Any]], highest_val: float, highest_label: str,
                                          lowest_val: float, lowest_label: str, trend: str, legends: List[str]) -> str:
        """
        Generates a readable paragraph explaining the contents of the graph.
        """
        if not data_points:
            return f"The uploaded image is recognized as a **{graph_type}** titled **'{title}'**. However, no data values could be estimated from the chart area."
            
        if graph_type == "Pie Chart":
            summary = f"This **Pie Chart** titled **'{title}'** details a composition map. "
            if legends:
                summary += f"It shows distribution across {len(data_points)} categories ({', '.join(legends)}). "
            if highest_val is not None:
                summary += f"The largest sector is **'{highest_label}'** representing **{highest_val}%** of the total, while the smallest sector is **'{lowest_label}'** at **{lowest_val}%**."
            return summary
            
        # General bar/line/scatter summary
        summary = f"The chart is identified as a **{graph_type}** titled **'{title}'**. "
        summary += f"It displays the relationship between **'{x_label}'** (X-axis) and **'{y_label}'** (Y-axis). "
        
        if legends:
            summary += f"The data features a legend outlining: **{', '.join(legends)}**. "
            
        summary += f"The values show an overall **{trend.lower()}** across **{len(data_points)}** observed points. "
        
        if highest_val is not None:
            summary += f"The peak value observed is **{highest_val}** at **'{highest_label}'**, "
            summary += f"and the lowest value is **{lowest_val}** at **'{lowest_label}'**. "
            
        return summary

    def _generate_markdown_report(self, graph_type: str, title: str, x_label: str, y_label: str, legends: List[str],
                                  data_points: List[Dict[str, Any]], highest_val: float, highest_label: str,
                                  lowest_val: float, lowest_label: str, trend: str, nl_summary: str) -> str:
        """
        Constructs a structured Markdown text report suitable for display and download.
        """
        legend_str = ", ".join(legends) if legends else "None"
        
        report = []
        report.append(f"# GRAPH ANALYSIS REPORT: {title.upper()}")
        report.append(f"**Graph Type:** {graph_type}")
        report.append(f"**X-Axis Metric:** {x_label}")
        report.append(f"**Y-Axis Metric:** {y_label}")
        report.append(f"**Legend Labels:** {legend_str}")
        report.append("")
        report.append("## Executive Summary")
        report.append(nl_summary)
        report.append("")
        report.append("## Key Insights")
        
        if highest_val is not None:
            report.append(f"- **Maximum Data Point:** '{highest_label}' with a value of **{highest_val}**")
            report.append(f"- **Minimum Data Point:** '{lowest_label}' with a value of **{lowest_val}**")
            
        if graph_type != "Pie Chart":
            report.append(f"- **Overall Trend:** The dataset displays a **{trend}**.")
            
        report.append("")
        report.append("## Estimated Data Values Table")
        report.append("| Index | Label (X-Value) | Estimated Value (Y-Value) |")
        report.append("| :--- | :--- | :--- |")
        
        for dp in data_points:
            report.append(f"| {dp['id']} | {dp['label']} | {dp['value']} |")
            
        report.append("")
        report.append("---")
        report.append("*Report generated automatically by AI-powered Graph Recognition Tool.*")
        
        return "\n".join(report)
