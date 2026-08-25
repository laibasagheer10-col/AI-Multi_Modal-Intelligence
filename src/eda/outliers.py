from typing import Dict, Any, Tuple
import pandas as pd


def analyze_outliers(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Detect outliers in numerical columns using the Interquartile Range (IQR) method.
    Outliers are kept intact for context; this function only generates analytical counts.
    """
    num_cols = df.select_dtypes(include=["number"]).columns
    summary = {}
    outlier_rows = pd.DataFrame()

    for col in num_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outliers_mask = (df[col] < lower_bound) | (df[col] > upper_bound)
        count = int(outliers_mask.sum())
        pct = round((count / len(df) * 100), 2) if len(df) > 0 else 0.0

        summary[col] = {
            "Q1": Q1,
            "Q3": Q3,
            "IQR": IQR,
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
            "outlier_count": count,
            "outlier_percentage": pct,
        }

    summary_df = pd.DataFrame(summary).T
    return summary_df, summary
