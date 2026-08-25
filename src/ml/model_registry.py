from typing import Dict, Any
from sklearn.linear_model import (
    LogisticRegression,
    LinearRegression,
    Ridge,
    Lasso,
    RidgeClassifier,
)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    AdaBoostClassifier,
    AdaBoostRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
)
from sklearn.svm import SVC, SVR
from sklearn.naive_bayes import GaussianNB


def get_classification_models() -> Dict[str, Any]:
    """
    Returns registry of 10 classification models.
    """
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "KNN Classifier": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree Classifier": DecisionTreeClassifier(random_state=42),
        "Random Forest Classifier": RandomForestClassifier(n_estimators=100, random_state=42),
        "Support Vector Classifier": SVC(probability=True, random_state=42),
        "Gaussian Naive Bayes": GaussianNB(),
        "Gradient Boosting Classifier": GradientBoostingClassifier(random_state=42),
        "AdaBoost Classifier": AdaBoostClassifier(random_state=42),
        "Extra Trees Classifier": ExtraTreesClassifier(n_estimators=100, random_state=42),
        "Ridge Classifier": RidgeClassifier(random_state=42),
    }


def get_regression_models() -> Dict[str, Any]:
    """
    Returns registry of 10 regression models.
    """
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0, random_state=42),
        "Lasso Regression": Lasso(alpha=1.0, random_state=42),
        "Decision Tree Regressor": DecisionTreeRegressor(random_state=42),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=100, random_state=42),
        "Gradient Boosting Regressor": GradientBoostingRegressor(random_state=42),
        "Support Vector Regressor": SVR(),
        "KNN Regressor": KNeighborsRegressor(n_neighbors=5),
        "Extra Trees Regressor": ExtraTreesRegressor(n_estimators=100, random_state=42),
        "AdaBoost Regressor": AdaBoostRegressor(random_state=42),
    }


def get_hyperparameter_grids() -> Dict[str, Dict[str, list]]:
    """
    Hyperparameter grids for GridSearchCV and RandomizedSearchCV.
    """
    return {
        "Logistic Regression": {"C": [0.1, 1.0, 10.0], "solver": ["lbfgs", "saga"]},
        "KNN Classifier": {"n_neighbors": [3, 5, 7, 9], "weights": ["uniform", "distance"]},
        "Decision Tree Classifier": {"max_depth": [3, 5, 10, None], "min_samples_split": [2, 5, 10]},
        "Random Forest Classifier": {"n_estimators": [50, 100], "max_depth": [5, 10, None]},
        "Support Vector Classifier": {"C": [0.1, 1.0, 10.0], "kernel": ["linear", "rbf"]},
        "Linear Regression": {},
        "Ridge Regression": {"alpha": [0.1, 1.0, 10.0, 100.0]},
        "Lasso Regression": {"alpha": [0.01, 0.1, 1.0, 10.0]},
        "Random Forest Regressor": {"n_estimators": [50, 100], "max_depth": [5, 10, None]},
        "Gradient Boosting Regressor": {"n_estimators": [50, 100], "learning_rate": [0.01, 0.1, 0.2]},
    }
