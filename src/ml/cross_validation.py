from typing import Dict, Any
import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, KFold, StratifiedKFold


def perform_cross_validation(
    pipeline,
    X,
    y,
    problem_type: str = "classification",
    cv_folds: int = 5,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Performs K-Fold (regression) or Stratified K-Fold (classification) cross-validation.
    """
    n_samples = len(X)
    if n_samples < 4:
        return {
            "cv_folds": 1,
            "mean_cv_score": 0.0,
            "std_cv_score": 0.0,
            "all_cv_scores": [0.0],
            "scoring_metric": "none",
        }

    actual_folds = min(cv_folds, n_samples)
    if problem_type.lower() == "classification":
        class_counts = pd.Series(y).value_counts()
        min_class_count = class_counts.min() if len(class_counts) > 0 else 0
        if min_class_count >= 2:
            actual_folds = min(actual_folds, int(min_class_count))
            cv_strategy = StratifiedKFold(n_splits=actual_folds, shuffle=True, random_state=random_state)
        else:
            cv_strategy = KFold(n_splits=max(2, min(actual_folds, 3)), shuffle=True, random_state=random_state)
        scoring = "f1_weighted"
    else:
        actual_folds = max(2, min(actual_folds, 5))
        cv_strategy = KFold(n_splits=actual_folds, shuffle=True, random_state=random_state)
        scoring = "r2"

    try:
        scores = cross_val_score(pipeline, X, y, cv=cv_strategy, scoring=scoring)
        mean_score = round(float(np.mean(scores)), 4)
        std_score = round(float(np.std(scores)), 4)
        all_scores = [round(float(s), 4) for s in scores]
    except Exception:
        mean_score = 0.0
        std_score = 0.0
        all_scores = [0.0]

    return {
        "cv_folds": actual_folds,
        "mean_cv_score": mean_score,
        "std_cv_score": std_score,
        "all_cv_scores": all_scores,
        "scoring_metric": scoring,
    }
