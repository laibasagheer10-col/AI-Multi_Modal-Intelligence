from typing import Dict, Any, Tuple
import pandas as pd


def get_dataset_overview(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Generate complete dataset overview (Shape, Columns, Types, Head/Tail, Memory).
    """
    return {
        "rows": len(df),
        "columns_count": len(df.columns),
        "columns": list(df.columns),
        "dtypes": df.dtypes.to_dict(),
        "shape": df.shape,
        "memory_usage": df.memory_usage(deep=True).sum(),
        "head": df.head(5),
        "tail": df.tail(5),
        "describe": df.describe(include="all"),
    }


def analyze_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Analyze missing values per column.
    """
    total_rows = len(df)
    missing_count = df.isnull().sum()
    missing_pct = (missing_count / total_rows * 100).round(2) if total_rows > 0 else 0

    missing_df = pd.DataFrame({
        "Column": df.columns,
        "Missing_Count": missing_count.values,
        "Missing_Percentage": missing_pct.values,
    })
    return missing_df


def analyze_duplicates(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Check for duplicate rows in the dataset.
    """
    total_rows = len(df)
    duplicate_rows = int(df.duplicated().sum())
    duplicate_pct = round((duplicate_rows / total_rows * 100), 2) if total_rows > 0 else 0.0

    return {
        "total_duplicates": duplicate_rows,
        "duplicate_percentage": duplicate_pct,
    }
