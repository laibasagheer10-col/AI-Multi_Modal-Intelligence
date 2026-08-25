from typing import Dict, Any
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV


def tune_hyperparameters(
    pipeline,
    param_grid: Dict[str, list],
    X_train,
    y_train,
    search_type: str = "grid",
    problem_type: str = "classification",
    n_iter: int = 10,
    cv_folds: int = 5,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Executes GridSearchCV or RandomizedSearchCV on model pipeline.
    """
    scoring = "f1_weighted" if problem_type.lower() == "classification" else "r2"

    # Prefix param grid keys with 'model__' to target pipeline model step
    prefixed_grid = {f"model__{k}": v for k, v in param_grid.items()}

    if search_type.lower() == "grid":
        search = GridSearchCV(
            pipeline,
            param_grid=prefixed_grid,
            cv=cv_folds,
            scoring=scoring,
            n_jobs=-1,
        )
    else:
        search = RandomizedSearchCV(
            pipeline,
            param_distributions=prefixed_grid,
            n_iter=n_iter,
            cv=cv_folds,
            scoring=scoring,
            random_state=random_state,
            n_jobs=-1,
        )

    search.fit(X_train, y_train)

    best_params_clean = {k.replace("model__", ""): v for k, v in search.best_params_.items()}

    return {
        "best_estimator": search.best_estimator_,
        "best_params": best_params_clean,
        "best_cv_score": round(float(search.best_score_), 4),
    }
