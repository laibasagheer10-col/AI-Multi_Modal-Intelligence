import sys
import unittest
from pathlib import Path
import numpy as np
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from src.deep_learning.ann.model import build_ann_model
from src.deep_learning.ann.trainer import train_ann, compare_ann_optimizers
from src.deep_learning.ann.predictor import predict_tabular
from src.deep_learning.cnn.model import build_cnn_model
from src.deep_learning.cnn.trainer import train_cnn, compare_cnn_augmentation
from src.deep_learning.cnn.predictor import predict_image
from src.deep_learning.evaluation import plot_training_curves


class TestDeepLearningModule(unittest.TestCase):

    def setUp(self):
        # Tabular synthetic data for ANN
        np.random.seed(42)
        self.X_tab = np.random.randn(100, 10)
        self.y_tab = np.random.randint(0, 2, 100)

        # Small image fixtures keep unit tests fast; the end-to-end runner uses MNIST.
        self.X_img = np.random.rand(40, 32, 32, 3).astype(np.float32)
        self.y_img = np.random.randint(0, 10, 40)

    def test_mnist_dataset_contract(self):
        (X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()
        self.assertEqual(X_train.shape[1:], (28, 28))
        self.assertEqual(X_test.shape[1:], (28, 28))
        self.assertEqual(len(np.unique(np.concatenate([y_train, y_test]))), 10)
        self.assertGreaterEqual(y_train.min(), 0)
        self.assertLessEqual(y_train.max(), 9)
        self.assertGreaterEqual(y_test.min(), 0)
        self.assertLessEqual(y_test.max(), 9)

    def test_ann_model_and_training(self):
        model = build_ann_model(input_dim=10, output_dim=1)
        self.assertIsNotNone(model)

        trained_model, history = train_ann(
            self.X_tab[:80], self.y_tab[:80], self.X_tab[80:], self.y_tab[80:], epochs=3
        )
        self.assertIn("accuracy", history)
        self.assertIn("val_accuracy", history)

        preds = predict_tabular(trained_model, self.X_tab[:5])
        self.assertEqual(len(preds), 5)

    def test_ann_optimizer_comparison(self):
        comp_df, histories = compare_ann_optimizers(
            self.X_tab[:80], self.y_tab[:80], self.X_tab[80:], self.y_tab[80:], epochs=2
        )
        self.assertEqual(len(comp_df), 3)
        self.assertIn("SGD", comp_df["Optimizer"].values)

    def test_cnn_model_and_training(self):
        model = build_cnn_model(input_shape=(32, 32, 3), num_classes=10)
        self.assertIsNotNone(model)

        trained_model, history = train_cnn(
            self.X_img[:30], self.y_img[:30], self.X_img[30:], self.y_img[30:], epochs=2
        )
        self.assertIn("accuracy", history)

        pred_dict = predict_image(trained_model, self.X_img[0])
        self.assertIn("predicted_class", pred_dict)
        self.assertIn("confidence", pred_dict)

    def test_cnn_augmentation_comparison(self):
        comp_df, models, histories = compare_cnn_augmentation(
            self.X_img[:20], self.y_img[:20],
            self.X_img[20:30], self.y_img[20:30],
            self.X_img[30:], self.y_img[30:],
            epochs=2
        )
        self.assertEqual(len(comp_df), 2)
        self.assertIn("no_augmentation", models)
        self.assertIn("with_augmentation", models)

    def test_model_saving_and_loading(self):
        model = build_ann_model(input_dim=10, output_dim=1)
        save_path = BASE_DIR / "reports" / "deep_learning" / "test_model.keras"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(save_path)
        self.assertTrue(save_path.exists())

        loaded_model = tf.keras.models.load_model(save_path)
        self.assertIsNotNone(loaded_model)


if __name__ == "__main__":
    unittest.main()
