import re
from typing import Tuple, Dict, Any
import pandas as pd
from pathlib import Path
from src.data_collection.config import PROCESSED_DATA_DIR


class DataCleaner:
    def __init__(self, raw_df: pd.DataFrame):
        self.raw_df = raw_df.copy()
        self.df = raw_df.copy()
        self.report: Dict[str, Any] = {}

        # Map fields for compatibility if they are named after Lead fields
        mapping = {
            "lead_id": "post_id",
            "description": "post_text",
            "lead_score": "score",
            "posted": "created_at",
            "link": "url"
        }
        for old_col, new_col in mapping.items():
            if old_col in self.df.columns and new_col not in self.df.columns:
                self.df[new_col] = self.df[old_col]

    def clean(self) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        required_columns = ["post_id", "subreddit", "title", "post_text", "author", "score", "created_at", "url", "email", "phone", "website", "matched_intent"]
        for col in required_columns:
            if col not in self.df.columns:
                self.df[col] = ""

        raw_count = len(self.df)

        # 1. Deduplicate records based on URL or title
        self.df.drop_duplicates(subset=["url"], keep="first", inplace=True)
        self.df.drop_duplicates(subset=["title", "subreddit"], keep="first", inplace=True)
        duplicates_removed = raw_count - len(self.df)

        # 2. Handle empty or missing titles/texts
        initial_after_dup = len(self.df)
        self.df["title"] = self.df["title"].fillna("").astype(str).str.strip()
        self.df["post_text"] = self.df["post_text"].fillna("").astype(str).str.strip()
        
        # Remove invalid records with empty title and empty post_text
        valid_mask = (self.df["title"] != "") | (self.df["post_text"] != "")
        invalid_records = int((~valid_mask).sum())
        self.df = self.df[valid_mask]

        # 3. Handle data types & clean text fields
        self.df["subreddit"] = self.df["subreddit"].fillna("unknown").astype(str).str.strip().str.lower()
        self.df["author"] = self.df["author"].fillna("unknown").astype(str).str.strip()
        self.df["score"] = pd.to_numeric(self.df["score"], errors="coerce").fillna(0).astype(int)

        # Basic text cleaning (remove extra whitespaces, unwanted controls)
        self.df["title"] = self.df["title"].apply(lambda s: re.sub(r"\s+", " ", s))
        self.df["post_text"] = self.df["post_text"].apply(lambda s: re.sub(r"\s+", " ", s))

        # Count total remaining missing values across dataset
        missing_values_count = int(self.df.isnull().sum().sum())

        clean_count = len(self.df)

        # 4. Generate Validation Report
        self.report = {
            "raw_records": raw_count,
            "clean_records": clean_count,
            "duplicates_removed": duplicates_removed,
            "missing_values": missing_values_count,
            "invalid_records": invalid_records,
            "final_columns": list(self.df.columns),
            "final_shape": self.df.shape,
        }

        return self.df, self.report

    def save_processed_data(self, filename: str = "reddit_clean.csv") -> str:
        processed_path = PROCESSED_DATA_DIR / filename
        self.df.to_csv(processed_path, index=False, encoding="utf-8-sig")
        return str(processed_path)
