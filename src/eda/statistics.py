from typing import Dict, Any, Tuple
import pandas as pd
from collections import Counter
import re


def safe_round(val, decimals=2) -> float:
    return 0.0 if pd.isna(val) else round(float(val), decimals)


def get_numerical_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate Mean, Median, Min, Max, Std Dev, and Quartiles for numerical columns.
    """
    num_df = df.select_dtypes(include=["number"])
    if num_df.empty:
        return pd.DataFrame()

    stats = pd.DataFrame({
        "Mean": num_df.mean(),
        "Median": num_df.median(),
        "Min": num_df.min(),
        "Max": num_df.max(),
        "Std_Dev": num_df.std().fillna(0.0),
        "Q1_25%": num_df.quantile(0.25),
        "Q2_50%": num_df.quantile(0.50),
        "Q3_75%": num_df.quantile(0.75),
    })
    return stats


def get_categorical_analysis(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Analyze categorical columns (unique values, frequencies, top categories).
    """
    cat_cols = df.select_dtypes(include=["object", "category"]).columns
    analysis = {}
    for col in cat_cols:
        analysis[col] = {
            "unique_count": df[col].nunique(),
            "top_categories": df[col].value_counts().head(5).to_dict(),
        }
    return analysis


def get_text_analysis(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Basic text analysis: Title length, Post text length, Word count, Top words.
    """
    text_df = df.copy()
    if "title" not in text_df.columns:
        text_df["title"] = ""
    if "post_text" not in text_df.columns:
        text_df["post_text"] = ""

    text_df["title_length"] = text_df["title"].fillna("").astype(str).str.len()
    text_df["post_text_length"] = text_df["post_text"].fillna("").astype(str).str.len()
    text_df["title_word_count"] = text_df["title"].fillna("").astype(str).apply(lambda s: len(s.split()))
    text_df["post_text_word_count"] = text_df["post_text"].fillna("").astype(str).apply(lambda s: len(s.split()))

    all_words = []
    for text in text_df["post_text"].dropna():
        words = re.findall(r"\b[a-zA-Z]{3,}\b", str(text).lower())
        all_words.extend(words)

    stopwords = {"and", "the", "for", "you", "that", "this", "with", "have", "are", "from", "your", "will", "can"}
    filtered_words = [w for w in all_words if w not in stopwords]
    top_words = dict(Counter(filtered_words).most_common(10))

    summary = {
        "avg_title_length": safe_round(text_df["title_length"].mean()),
        "avg_post_text_length": safe_round(text_df["post_text_length"].mean()),
        "avg_title_words": safe_round(text_df["title_word_count"].mean()),
        "avg_post_words": safe_round(text_df["post_text_word_count"].mean()),
        "top_frequent_words": top_words,
    }
    return text_df, summary
