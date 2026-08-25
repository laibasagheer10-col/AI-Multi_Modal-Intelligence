from typing import Optional
import pandas as pd
from pathlib import Path
from src.data_collection.config import PROCESSED_DATA_DIR


def load_reddit_data(file_path: Optional[str] = None) -> pd.DataFrame:
    """
    Reusable loader function for EDA (Phase 2) and ML (Later Phases).
    Reads the cleaned Reddit dataset into a Pandas DataFrame.
    """
    if file_path is None:
        target_file = PROCESSED_DATA_DIR / "reddit_clean.csv"
    else:
        target_file = Path(file_path)

    if not target_file.exists():
        raise FileNotFoundError(f"Processed dataset not found at {target_file}. Run the data pipeline first.")

    return pd.read_csv(target_file)
