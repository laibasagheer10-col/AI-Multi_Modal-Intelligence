from typing import Dict, Any, List, Tuple
from sklearn.ensemble import (
    VotingClassifier,
    VotingRegressor,
    BaggingClassifier,
    BaggingRegressor,
    AdaBoostClassifier,
    AdaBoostRegressor,
    StackingClassifier,
    StackingRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge


def build_ensemble_models(
    base_estimators: List[Tuple[str, Any]],
    problem_type: str = "classification",
) -> Dict[str, Any]:
    """
    Constructs Voting, Bagging, Boosting, and Stacking ensemble models.
    """
    ensembles = {}
    if not base_estimators:
        return ensembles

    if problem_type.lower() == "classification":
        # 1. Voting Classifier
        ensembles["Voting Ensemble"] = VotingClassifier(
            estimators=base_estimators[:3], voting="soft"
        )
        # 2. Bagging Classifier
        ensembles["Bagging Ensemble"] = BaggingClassifier(
            estimator=base_estimators[0][1], n_estimators=10, random_state=42
        )
        # 3. Boosting Ensemble
        ensembles["Boosting Ensemble"] = AdaBoostClassifier(
            estimator=base_estimators[0][1], n_estimators=50, random_state=42
        )
        # 4. Stacking Classifier
        ensembles["Stacking Ensemble"] = StackingClassifier(
            estimators=base_estimators[:3], final_estimator=LogisticRegression()
        )
    else:
        # 1. Voting Regressor
        ensembles["Voting Ensemble"] = VotingRegressor(
            estimators=base_estimators[:3]
        )
        # 2. Bagging Regressor
        ensembles["Bagging Ensemble"] = BaggingRegressor(
            estimator=base_estimators[0][1], n_estimators=10, random_state=42
        )
        # 3. Boosting Ensemble
        ensembles["Boosting Ensemble"] = AdaBoostRegressor(
            estimator=base_estimators[0][1], n_estimators=50, random_state=42
        )
        # 4. Stacking Regressor
        ensembles["Stacking Ensemble"] = StackingRegressor(
            estimators=base_estimators[:3], final_estimator=Ridge()
        )

    return ensembles
