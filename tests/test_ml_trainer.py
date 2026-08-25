import sys
import unittest
from pathlib import Path
import pandas as pd
from sklearn.datasets import load_iris, load_diabetes

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from src.ml.trainer import UniversalTrainer
from src.ml.model_registry import get_classification_models, get_regression_models


class TestUniversalMLTrainer(unittest.TestCase):

    def setUp(self):
        # 1. Classification sample
        iris = load_iris()
        self.df_clf = pd.DataFrame(iris.data, columns=iris.feature_names)
        self.df_clf["target"] = iris.target

        # 2. Regression sample
        diab = load_diabetes()
        self.df_reg = pd.DataFrame(diab.data, columns=diab.feature_names)
        self.df_reg["target"] = diab.target

    def test_model_registries(self):
        clf_models = get_classification_models()
        reg_models = get_regression_models()
        self.assertEqual(len(clf_models), 10)
        self.assertEqual(len(reg_models), 10)

    def test_classification_pipeline(self):
        trainer = UniversalTrainer(
            df=self.df_clf,
            target_column="target",
            problem_type="classification",
            selected_models=["Logistic Regression", "KNN Classifier", "Random Forest Classifier"],
        )
        res_df = trainer.train_and_evaluate()
        self.assertEqual(len(res_df), 3)
        self.assertIn("f1_score", res_df.columns)

        tune_df = trainer.tune_models(top_n=1)
        self.assertIsNotNone(tune_df)

        ens_df = trainer.train_ensembles()
        self.assertGreater(len(ens_df), 0)

        best = trainer.select_best_model()
        self.assertIn("model_name", best)

    def test_regression_pipeline(self):
        trainer = UniversalTrainer(
            df=self.df_reg,
            target_column="target",
            problem_type="regression",
            selected_models=["Linear Regression", "Ridge Regression", "Random Forest Regressor"],
        )
        res_df = trainer.train_and_evaluate()
        self.assertEqual(len(res_df), 3)
        self.assertIn("r2_score", res_df.columns)

        ens_df = trainer.train_ensembles()
        self.assertGreater(len(ens_df), 0)

        best = trainer.select_best_model()
        self.assertIn("model_name", best)


if __name__ == "__main__":
    unittest.main()
