import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from src.deep_learning.ann.model import (
    build_custom_ann_model,
    calculate_architecture_table,
    generate_layer_explanations,
    get_keras_model_summary_text,
    SUPPORTED_ACTIVATIONS,
    SUPPORTED_OPTIMIZERS,
)
from src.deep_learning.ann.trainer import (
    train_custom_ann,
    evaluate_custom_ann,
)
from src.deep_learning.ann.predictor import predict_custom_ann_single
from src.ml.preprocessing import build_preprocessor, prepare_data


class TestDynamicANNModule(unittest.TestCase):

    def setUp(self):
        np.random.seed(42)
        # Synthetic binary classification dataframe
        self.df_binary = pd.DataFrame({
            "age": np.random.randint(18, 70, size=100),
            "income": np.random.uniform(20000, 120000, size=100),
            "gender": np.random.choice(["Male", "Female"], size=100),
            "subscribed": np.random.choice(["Yes", "No"], size=100),
        })

        # Synthetic multiclass dataframe
        self.df_multiclass = pd.DataFrame({
            "feature1": np.random.randn(120),
            "feature2": np.random.randn(120),
            "category": np.random.choice(["A", "B", "C"], size=120),
            "target_class": np.random.choice(["Low", "Medium", "High"], size=120),
        })

        # Synthetic regression dataframe
        self.df_regression = pd.DataFrame({
            "sqft": np.random.uniform(500, 3500, size=100),
            "bedrooms": np.random.randint(1, 6, size=100),
            "location": np.random.choice(["Urban", "Suburban", "Rural"], size=100),
            "price": np.random.uniform(100000, 800000, size=100),
        })

    def test_supported_activations_and_optimizers(self):
        self.assertIn("relu", SUPPORTED_ACTIVATIONS)
        self.assertIn("sigmoid", SUPPORTED_ACTIVATIONS)
        self.assertIn("adam", SUPPORTED_OPTIMIZERS)
        self.assertIn("sgd", SUPPORTED_OPTIMIZERS)

    def test_parameter_table_calculation(self):
        hidden_layers = [
            {"neurons": 128, "activation": "relu"},
            {"neurons": 64, "activation": "sigmoid"},
        ]
        input_dim = 10
        output_dim = 1
        output_act = "sigmoid"

        table = calculate_architecture_table(
            input_dim=input_dim,
            hidden_layers=hidden_layers,
            output_dim=output_dim,
            output_activation=output_act,
        )

        # Expected:
        # Layer 0 (Input): 0 params
        # Layer 1 (Dense 128): (10 * 128) + 128 = 1408
        # Layer 2 (Dense 64): (128 * 64) + 64 = 8256
        # Layer 3 (Output 1): (64 * 1) + 1 = 65
        self.assertEqual(len(table), 4)
        self.assertEqual(table.iloc[0]["Parameters"], 0)
        self.assertEqual(table.iloc[1]["Parameters"], 1408)
        self.assertEqual(table.iloc[2]["Parameters"], 8256)
        self.assertEqual(table.iloc[3]["Parameters"], 65)
        self.assertEqual(int(table["Parameters"].sum()), 9729)

    def test_binary_classification_pipeline(self):
        # 1. Prepare data
        X_raw, y_raw, (X_train_raw, X_test_raw, y_train_raw, y_test_raw), label_enc = prepare_data(
            df=self.df_binary,
            target_column="subscribed",
            feature_columns=["age", "income", "gender"],
            problem_type="classification",
            test_size=0.2,
            random_state=42,
        )

        preprocessor = build_preprocessor(X_train_raw)
        X_train_proc = preprocessor.fit_transform(X_train_raw)
        X_test_proc = preprocessor.transform(X_test_raw)

        # 2. Build model
        hidden_layers = [
            {"neurons": 32, "activation": "relu"},
            {"neurons": 16, "activation": "sigmoid"},
        ]
        model = build_custom_ann_model(
            input_dim=X_train_proc.shape[1],
            hidden_layers=hidden_layers,
            output_dim=1,
            output_activation="sigmoid",
            optimizer_name="adam",
            learning_rate=0.01,
            problem_type="classification",
        )

        # 3. Train
        trained_model, history = train_custom_ann(
            model=model,
            X_train=X_train_proc[:60],
            y_train=y_train_raw.values[:60],
            X_val=X_train_proc[60:],
            y_val=y_train_raw.values[60:],
            epochs=3,
            batch_size=16,
        )
        self.assertIn("loss", history)
        self.assertIn("val_loss", history)

        # 4. Evaluate
        target_names = [str(c) for c in label_enc.classes_]
        eval_res = evaluate_custom_ann(
            model=trained_model,
            X_test=X_test_proc,
            y_test=y_test_raw.values,
            problem_type="classification",
            target_names=target_names,
        )
        self.assertIn("accuracy", eval_res)
        self.assertIn("confusion_matrix", eval_res)
        self.assertIn("classification_report", eval_res)

        # 5. Predict single sample
        sample_input = {"age": 30, "income": 50000.0, "gender": "Female"}
        pred_res = predict_custom_ann_single(
            model=trained_model,
            input_dict=sample_input,
            feature_names=["age", "income", "gender"],
            preprocessor=preprocessor,
            problem_type="classification",
            label_encoder=label_enc,
        )
        self.assertIn("prediction", pred_res)
        self.assertIn(pred_res["prediction"], target_names)
        self.assertIn("probabilities", pred_res)

    def test_multiclass_pipeline(self):
        X_raw, y_raw, (X_train_raw, X_test_raw, y_train_raw, y_test_raw), label_enc = prepare_data(
            df=self.df_multiclass,
            target_column="target_class",
            feature_columns=["feature1", "feature2", "category"],
            problem_type="classification",
            test_size=0.2,
            random_state=42,
        )

        preprocessor = build_preprocessor(X_train_raw)
        X_train_proc = preprocessor.fit_transform(X_train_raw)
        X_test_proc = preprocessor.transform(X_test_raw)

        num_classes = len(label_enc.classes_)
        model = build_custom_ann_model(
            input_dim=X_train_proc.shape[1],
            hidden_layers=[{"neurons": 16, "activation": "relu"}],
            output_dim=num_classes,
            output_activation="softmax",
            optimizer_name="sgd",
            learning_rate=0.01,
            problem_type="classification",
        )

        trained_model, history = train_custom_ann(
            model=model,
            X_train=X_train_proc[:70],
            y_train=y_train_raw.values[:70],
            X_val=X_train_proc[70:],
            y_val=y_train_raw.values[70:],
            epochs=2,
            batch_size=16,
        )

        target_names = [str(c) for c in label_enc.classes_]
        eval_res = evaluate_custom_ann(
            model=trained_model,
            X_test=X_test_proc,
            y_test=y_test_raw.values,
            problem_type="classification",
            target_names=target_names,
        )
        self.assertIn("accuracy", eval_res)

        # Single prediction
        pred_res = predict_custom_ann_single(
            model=trained_model,
            input_dict={"feature1": 0.5, "feature2": -0.2, "category": "A"},
            feature_names=["feature1", "feature2", "category"],
            preprocessor=preprocessor,
            problem_type="classification",
            label_encoder=label_enc,
        )
        self.assertIn(pred_res["prediction"], target_names)

    def test_regression_pipeline(self):
        X_raw, y_raw, (X_train_raw, X_test_raw, y_train_raw, y_test_raw), label_enc = prepare_data(
            df=self.df_regression,
            target_column="price",
            feature_columns=["sqft", "bedrooms", "location"],
            problem_type="regression",
            test_size=0.2,
            random_state=42,
        )

        preprocessor = build_preprocessor(X_train_raw)
        X_train_proc = preprocessor.fit_transform(X_train_raw)
        X_test_proc = preprocessor.transform(X_test_raw)

        model = build_custom_ann_model(
            input_dim=X_train_proc.shape[1],
            hidden_layers=[{"neurons": 32, "activation": "relu"}],
            output_dim=1,
            output_activation="linear",
            optimizer_name="adam",
            learning_rate=0.01,
            problem_type="regression",
        )

        trained_model, history = train_custom_ann(
            model=model,
            X_train=X_train_proc[:60],
            y_train=y_train_raw.values[:60],
            X_val=X_train_proc[60:],
            y_val=y_train_raw.values[60:],
            epochs=2,
            batch_size=16,
        )

        eval_res = evaluate_custom_ann(
            model=trained_model,
            X_test=X_test_proc,
            y_test=y_test_raw.values,
            problem_type="regression",
        )
        self.assertIn("r2_score", eval_res)
        self.assertIn("mae", eval_res)
        self.assertIn("mse", eval_res)
        self.assertIn("rmse", eval_res)
        self.assertIn("residuals", eval_res)

        # Single prediction
        pred_res = predict_custom_ann_single(
            model=trained_model,
            input_dict={"sqft": 1800, "bedrooms": 3, "location": "Suburban"},
            feature_names=["sqft", "bedrooms", "location"],
            preprocessor=preprocessor,
            problem_type="regression",
        )
        self.assertIsInstance(pred_res["prediction"], (int, float))


if __name__ == "__main__":
    unittest.main()
