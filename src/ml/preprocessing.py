from typing import Tuple, List, Optional
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """
    Constructs a ColumnTransformer pipeline for numerical and categorical features.
    Fitted ONLY on training data to prevent data leakage.
    """
    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    transformers = []
    if num_cols:
        num_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("num", num_pipeline, num_cols))

    if cat_cols:
        cat_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=50)),
        ])
        transformers.append(("cat", cat_pipeline, cat_cols))

    if not transformers:
        # Fallback if no columns
        transformers.append(("num", Pipeline([("scaler", StandardScaler())]), []))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )

    return preprocessor


def prepare_data(
    df: pd.DataFrame,
    target_column: str,
    feature_columns: Optional[List[str]] = None,
    problem_type: str = "classification",
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.Series, Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series], Optional[LabelEncoder]]:
    """
    Separates X and y, applies label encoding for categorical targets, and performs train_test_split safely.
    """
    if target_column not in df.columns:
        raise KeyError(f"Target column '{target_column}' not found in dataset.")

    # Drop rows where target is NaN
    valid_df = df.dropna(subset=[target_column]).copy()
    if len(valid_df) < 5:
        raise ValueError(f"Dataset has only {len(valid_df)} valid samples after removing missing target rows.")

    if feature_columns:
        selected_feats = [c for c in feature_columns if c in valid_df.columns and c != target_column]
        if not selected_feats:
            selected_feats = [c for c in valid_df.columns if c != target_column]
        X = valid_df[selected_feats]
    else:
        X = valid_df.drop(columns=[target_column])

    y_raw = valid_df[target_column]
    label_encoder = None

    if problem_type.lower() == "classification":
        # If target is string/object or non-integer, encode with LabelEncoder
        if y_raw.dtype == "object" or y_raw.dtype.name == "category" or not np.issubdtype(y_raw.dtype, np.number):
            label_encoder = LabelEncoder()
            y = pd.Series(label_encoder.fit_transform(y_raw.astype(str)), index=valid_df.index, name=target_column)
        else:
            y = y_raw
        
        # Check if stratification is possible
        class_counts = y.value_counts()
        stratify = y if (len(class_counts) > 1 and class_counts.min() >= 2) else None
    else:
        y = pd.to_numeric(y_raw, errors="coerce")
        # Drop rows where y could not be converted to numeric
        if y.isna().any():
            valid_mask = ~y.isna()
            X = X[valid_mask]
            y = y[valid_mask]
        stratify = None

    n_samples = len(X)
    actual_test_size = test_size
    if n_samples * test_size < 1:
        actual_test_size = 1 / n_samples

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=actual_test_size, random_state=random_state, stratify=stratify
    )

    return X, y, (X_train, X_test, y_train, y_test), label_encoder
