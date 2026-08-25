import pandas as pd


def get_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate Pearson correlation matrix for numerical columns.
    """
    num_df = df.select_dtypes(include=["number"])
    if num_df.empty:
        return pd.DataFrame()
    return num_df.corr(method="pearson").round(4)
