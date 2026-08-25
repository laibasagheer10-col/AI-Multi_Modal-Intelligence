from pathlib import Path
from typing import Dict, Any, List, Optional
import pandas as pd
from sklearn.pipeline import Pipeline

from src.ml.model_registry import (
    get_classification_models,
    get_regression_models,
    get_hyperparameter_grids,
)
from src.ml.preprocessing import prepare_data, build_preprocessor
from src.ml.classification import evaluate_classification
from src.ml.regression import evaluate_regression
from src.ml.cross_validation import perform_cross_validation
from src.ml.tuning import tune_hyperparameters
from src.ml.ensembles import build_ensemble_models
from src.ml.evaluation import generate_ml_visualizations

REPORTS_ML_DIR = Path(__file__).resolve().parent.parent.parent / "reports" / "ml"
FIGURES_ML_DIR = REPORTS_ML_DIR / "figures"


class UniversalTrainer:
    def __init__(
        self,
        df: pd.DataFrame,
        target_column: str,
        problem_type: str = "classification",
        feature_columns: Optional[List[str]] = None,
        selected_models: Optional[List[str]] = None,
        test_size: float = 0.2,
        random_state: int = 42,
    ):
        self.df = df
        self.target_column = target_column
        self.problem_type = problem_type.lower()
        self.feature_columns = feature_columns
        self.selected_models = selected_models
        self.test_size = test_size
        self.random_state = random_state

        REPORTS_ML_DIR.mkdir(parents=True, exist_ok=True)
        FIGURES_ML_DIR.mkdir(parents=True, exist_ok=True)

        self.X, self.y, (self.X_train, self.X_test, self.y_train, self.y_test), self.label_encoder = prepare_data(
            self.df,
            self.target_column,
            feature_columns=self.feature_columns,
            problem_type=self.problem_type,
            test_size=self.test_size,
            random_state=self.random_state,
        )
        self.feature_names = list(self.X.columns)

        self.preprocessor = build_preprocessor(self.X_train)

        if self.problem_type == "classification":
            self.model_registry = get_classification_models()
        else:
            self.model_registry = get_regression_models()

        if self.selected_models:
            self.model_registry = {
                k: v for k, v in self.model_registry.items() if k in self.selected_models
            }

        self.results: List[Dict[str, Any]] = []
        self.tuning_results: List[Dict[str, Any]] = []
        self.ensemble_results: List[Dict[str, Any]] = []

    def train_and_evaluate(self) -> pd.DataFrame:
        """
        Executes pipeline fitting, baseline predictions, metric evaluation, & cross-validation.
        """
        self.results = []
        for name, model in self.model_registry.items():
            print(f"Training model: {name}...")
            pipeline = Pipeline([
                ("preprocessor", self.preprocessor),
                ("model", model),
            ])

            pipeline.fit(self.X_train, self.y_train)
            y_pred = pipeline.predict(self.X_test)

            if self.problem_type == "classification":
                y_proba = None
                if hasattr(pipeline, "predict_proba"):
                    try:
                        y_proba = pipeline.predict_proba(self.X_test)
                    except Exception:
                        y_proba = None
                metrics = evaluate_classification(self.y_test, y_pred, y_proba)
            else:
                metrics = evaluate_regression(self.y_test, y_pred)

            cv_res = perform_cross_validation(
                pipeline, self.X_train, self.y_train, problem_type=self.problem_type
            )

            res_entry = {
                "model_name": name,
                "problem_type": self.problem_type,
                "cv_score": cv_res["mean_cv_score"],
                "cv_std": cv_res["std_cv_score"],
            }
            res_entry.update(metrics)
            res_entry["pipeline"] = pipeline
            res_entry["eval_metrics"] = metrics
            self.results.append(res_entry)

        # Sort results by primary metric
        if self.problem_type == "classification":
            self.results.sort(key=lambda x: x.get("f1_score", 0), reverse=True)
        else:
            self.results.sort(key=lambda x: x.get("r2_score", -999), reverse=True)

        return pd.DataFrame(self.results)

    def tune_models(self, top_n: int = 2) -> pd.DataFrame:
        """
        Tunes hyper-parameters for top N performant models.
        """
        grids = get_hyperparameter_grids()
        self.tuning_results = []

        for item in self.results[:top_n]:
            name = item["model_name"]
            if name not in grids or not grids[name]:
                continue

            print(f"Tuning model: {name}...")
            param_grid = grids[name]
            pipeline = item["pipeline"]

            tune_res = tune_hyperparameters(
                pipeline,
                param_grid,
                self.X_train,
                self.y_train,
                search_type="grid",
                problem_type=self.problem_type,
            )

            best_pipe = tune_res["best_estimator"]
            y_pred = best_pipe.predict(self.X_test)

            if self.problem_type == "classification":
                post_metrics = evaluate_classification(self.y_test, y_pred)
                pre_score = item["f1_score"]
                post_score = post_metrics["f1_score"]
            else:
                post_metrics = evaluate_regression(self.y_test, y_pred)
                pre_score = item["r2_score"]
                post_score = post_metrics["r2_score"]

            self.tuning_results.append({
                "model_name": name,
                "best_params": str(tune_res["best_params"]),
                "best_cv_score": tune_res["best_cv_score"],
                "pre_tuning_test_score": pre_score,
                "post_tuning_test_score": post_score,
            })

        return pd.DataFrame(self.tuning_results)

    def train_ensembles(self) -> pd.DataFrame:
        """
        Builds & evaluates Voting, Bagging, Boosting, and Stacking ensembles.
        """
        base_estimators = [(r["model_name"], r["pipeline"].named_steps["model"]) for r in self.results[:3]]
        ensembles = build_ensemble_models(base_estimators, problem_type=self.problem_type)
        self.ensemble_results = []

        for name, model in ensembles.items():
            print(f"Training ensemble: {name}...")
            pipeline = Pipeline([
                ("preprocessor", self.preprocessor),
                ("model", model),
            ])

            try:
                pipeline.fit(self.X_train, self.y_train)
                y_pred = pipeline.predict(self.X_test)

                if self.problem_type == "classification":
                    metrics = evaluate_classification(self.y_test, y_pred)
                else:
                    metrics = evaluate_regression(self.y_test, y_pred)

                res_entry = {"model_name": name, "type": "Ensemble"}
                res_entry.update(metrics)
                self.ensemble_results.append(res_entry)
            except Exception as e:
                print(f"Ensemble {name} training failed: {e}")

        return pd.DataFrame(self.ensemble_results)

    def select_best_model(self) -> Dict[str, Any]:
        """
        Identifies the best overall model based on evaluation metric.
        """
        if not self.results:
            return {}
        best = self.results[0]
        return {
            "model_name": best["model_name"],
            "problem_type": self.problem_type,
            "best_cv_score": best["cv_score"],
            "test_metrics": best["eval_metrics"],
            "pipeline": best.get("pipeline"),
        }

    def save_best_model(self, output_dir: Optional[Path] = None) -> str:
        """
        Serializes the best trained model using joblib under models/trained/.
        """
        import joblib
        save_dir = output_dir or (Path(__file__).resolve().parent.parent.parent / "models" / "trained")
        save_dir.mkdir(parents=True, exist_ok=True)
        
        best = self.select_best_model()
        if not best or "pipeline" not in best:
            return ""

        model_filename = save_dir / f"best_{self.problem_type}_model.joblib"
        joblib.dump(best["pipeline"], model_filename)
        return str(model_filename)

    def save_reports_and_visualizations(self) -> Dict[str, str]:
        """
        Saves ML output tables & figure visualizations under reports/ml/.
        """
        clean_results = []
        for r in self.results:
            entry = {k: v for k, v in r.items() if k not in ["pipeline", "eval_metrics"]}
            clean_results.append(entry)

        res_df = pd.DataFrame(clean_results)
        comp_csv = REPORTS_ML_DIR / "model_comparison.csv"
        res_df.to_csv(comp_csv, index=False)

        if self.problem_type == "classification":
            specific_csv = REPORTS_ML_DIR / "classification_results.csv"
        else:
            specific_csv = REPORTS_ML_DIR / "regression_results.csv"
        res_df.to_csv(specific_csv, index=False)

        if self.tuning_results:
            pd.DataFrame(self.tuning_results).to_csv(REPORTS_ML_DIR / "tuning_results.csv", index=False)

        if self.ensemble_results:
            pd.DataFrame(self.ensemble_results).to_csv(REPORTS_ML_DIR / "ensemble_results.csv", index=False)

        charts = generate_ml_visualizations(
            self.results,
            self.problem_type,
            FIGURES_ML_DIR,
            X_test=self.X_test,
            y_test=self.y_test,
        )

        return {
            "model_comparison_csv": str(comp_csv),
            "specific_results_csv": str(specific_csv),
            "charts": charts,
        }

    def predict_single(self, input_dict: Dict[str, Any], model_name: Optional[str] = None) -> Dict[str, Any]:
        """
        Runs single sample inference using the trained pipeline with original feature names.
        """
        # Find requested pipeline or best pipeline
        selected_res = None
        if model_name:
            for r in self.results:
                if r["model_name"] == model_name:
                    selected_res = r
                    break
        if not selected_res and self.results:
            selected_res = self.results[0]

        if not selected_res or "pipeline" not in selected_res:
            raise ValueError("No trained pipeline available for inference.")

        pipeline = selected_res["pipeline"]
        sample_df = pd.DataFrame([input_dict])[self.feature_names]

        raw_pred = pipeline.predict(sample_df)[0]

        if self.problem_type == "classification":
            decoded_pred = raw_pred
            if self.label_encoder is not None:
                try:
                    decoded_pred = self.label_encoder.inverse_transform([int(raw_pred)])[0]
                except Exception:
                    decoded_pred = str(raw_pred)
            
            probabilities = {}
            if hasattr(pipeline, "predict_proba"):
                try:
                    proba = pipeline.predict_proba(sample_df)[0]
                    if self.label_encoder is not None and len(self.label_encoder.classes_) == len(proba):
                        for cls_name, p in zip(self.label_encoder.classes_, proba):
                            probabilities[str(cls_name)] = round(float(p) * 100, 2)
                    elif hasattr(pipeline.named_steps.get("model"), "classes_"):
                        for cls_name, p in zip(pipeline.named_steps["model"].classes_, proba):
                            probabilities[str(cls_name)] = round(float(p) * 100, 2)
                except Exception:
                    probabilities = {}

            return {
                "prediction": decoded_pred,
                "raw_prediction": raw_pred,
                "probabilities": probabilities,
                "model_name": selected_res["model_name"],
            }
        else:
            return {
                "prediction": round(float(raw_pred), 4),
                "raw_prediction": float(raw_pred),
                "model_name": selected_res["model_name"],
            }
