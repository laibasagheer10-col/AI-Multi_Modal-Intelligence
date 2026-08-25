import sys
import io
from pathlib import Path

# Ensure UTF-8 output encoding for Windows console
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    except Exception:
        pass
if sys.stderr.encoding != 'utf-8':
    try:
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    except Exception:
        pass

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer, fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from src.deep_learning.ann.trainer import train_ann, compare_ann_optimizers
from src.deep_learning.ann.predictor import predict_tabular
from src.deep_learning.cnn.trainer import compare_cnn_augmentation
from src.deep_learning.cnn.augmentation import build_data_augmentation
from src.deep_learning.cnn.predictor import predict_image
from src.deep_learning.evaluation import plot_training_curves

REPORTS_DL_DIR = BASE_DIR / "reports" / "deep_learning"
REPORTS_CNN_DIR = REPORTS_DL_DIR / "cnn"
MODELS_DL_DIR = BASE_DIR / "models" / "deep_learning"

REPORTS_DL_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_CNN_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DL_DIR.mkdir(parents=True, exist_ok=True)


def _save_sample_images(images, labels, output_path, title):
    fig, axes = plt.subplots(2, 5, figsize=(10, 4))
    for index, axis in enumerate(axes.flat):
        axis.imshow(images[index].squeeze(), cmap="gray", vmin=0, vmax=1)
        axis.set_title(f"Label: {int(labels[index])}")
        axis.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def _image_hashes(images):
    import hashlib

    return {hashlib.sha256(image.tobytes()).digest() for image in images}


def _print_mnist_sanity_report(y_train, y_val, y_test, image_shape):
    print("\nMNIST Dataset Sanity Check")
    print(f"Dataset: MNIST")
    print(f"Train samples: {len(y_train)}")
    print(f"Validation samples: {len(y_val)}")
    print(f"Test samples: {len(y_test)}")
    print(f"Image shape: {image_shape}")
    print("Number of classes: 10")
    print(f"Train class distribution: {np.bincount(y_train, minlength=10).tolist()}")
    print(f"Validation class distribution: {np.bincount(y_val, minlength=10).tolist()}")
    print(f"Test class distribution: {np.bincount(y_test, minlength=10).tolist()}")
    print(f"Label range: {int(y_train.min())}-{int(y_train.max())}")
    print("Pixel range: 0.0-1.0")


def run_deep_learning_pipeline():
    print("====================================")
    print("    DEEP LEARNING MODULE PIPELINE   ")
    print("====================================\n")

    # --------------------------------------------------
    # 1. ANN TABULAR MODEL TRAINING & OPTIMIZER COMPARISON
    # --------------------------------------------------
    print("--- 1. ANN TABULAR DEEP LEARNING ---")
    cancer = load_breast_cancer()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(cancer.data)
    y = cancer.target

    X_train, X_temp, y_train, y_temp = train_test_split(X_scaled, y, test_size=0.3, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

    print(f"Dataset Loaded: Breast Cancer ({X_scaled.shape[0]} samples, {X_scaled.shape[1]} features)")

    print("\nRunning ANN Optimizer Comparison (SGD vs Adam vs RMSprop)...")
    opt_comp_df, opt_histories = compare_ann_optimizers(X_train, y_train, X_val, y_val, epochs=25)
    print(opt_comp_df.to_string(index=False))
    opt_comp_df.to_csv(REPORTS_DL_DIR / "ann_optimizer_comparison.csv", index=False)

    best_ann_model, best_ann_hist = train_ann(X_train, y_train, X_val, y_val, epochs=30, optimizer_name="adam")
    ann_plots = plot_training_curves(best_ann_hist, "ANN", REPORTS_DL_DIR)
    print(f"\nANN Training Curves Saved: {ann_plots}")

    ann_model_path = MODELS_DL_DIR / "ann_model.keras"
    best_ann_model.save(ann_model_path)
    print(f"ANN Model saved to: {ann_model_path}")

    # Reusable ANN Inference Test
    sample_tabular = X_test[:3]
    ann_preds = predict_tabular(best_ann_model, sample_tabular)
    print(f"ANN Sample Predictions: {ann_preds}")

    # --------------------------------------------------
    # 2. CNN IMAGE MODEL TRAINING & AUGMENTATION COMPARISON
    # --------------------------------------------------
    print("\n--- 2. CNN IMAGE DEEP LEARNING ---")
    # Load the official MNIST train/test split and reserve validation data from train only.
    tf.keras.utils.set_random_seed(42)
    (X_train_full, y_train_full), (X_test_img, y_test_img) = tf.keras.datasets.mnist.load_data()
    X_train_full = X_train_full.astype(np.float32) / 255.0
    X_test_img = X_test_img.astype(np.float32) / 255.0
    X_train_full = np.expand_dims(X_train_full, axis=-1)
    X_test_img = np.expand_dims(X_test_img, axis=-1)

    train_indices, val_indices = train_test_split(
        np.arange(len(y_train_full)),
        test_size=0.1,
        random_state=42,
        stratify=y_train_full,
    )
    X_train_img, y_train_img = X_train_full[train_indices], y_train_full[train_indices]
    X_val_img, y_val_img = X_train_full[val_indices], y_train_full[val_indices]

    assert set(train_indices).isdisjoint(val_indices)
    assert not (_image_hashes(X_train_img) & _image_hashes(X_val_img))
    assert not (_image_hashes(X_train_img) & _image_hashes(X_test_img))
    assert not (_image_hashes(X_val_img) & _image_hashes(X_test_img))
    assert np.all((y_train_img >= 0) & (y_train_img <= 9))
    assert np.all((X_train_img >= 0) & (X_train_img <= 1))
    _print_mnist_sanity_report(y_train_img, y_val_img, y_test_img, X_train_img.shape[1:])

    print("\nRunning CNN Augmentation Comparison (Model A: No Aug VS Model B: With Aug)...")
    aug_comp_df, cnn_models, cnn_histories = compare_cnn_augmentation(
        X_train_img, y_train_img, X_val_img, y_val_img, X_test_img, y_test_img, epochs=10
    )
    print(aug_comp_df.to_string(index=False))
    aug_comp_df.to_csv(REPORTS_DL_DIR / "cnn_augmentation_comparison.csv", index=False)

    comparison_plot = aug_comp_df.set_index("Experiment")[[
        "Train_Accuracy", "Val_Accuracy", "Test_Accuracy",
    ]]
    comparison_plot.plot(kind="bar", ylim=(0, 1), figsize=(8, 5), color=["#2a9d8f", "#e9c46a", "#e76f51"])
    plt.title("MNIST CNN Augmentation Comparison")
    plt.ylabel("Accuracy")
    plt.xticks(rotation=0)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(REPORTS_CNN_DIR / "mnist_augmentation_comparison.png", dpi=200)
    plt.close()

    _save_sample_images(
        X_test_img[:10],
        y_test_img[:10],
        REPORTS_CNN_DIR / "mnist_sample_images.png",
        "MNIST Sample Images",
    )
    augmentation_preview = build_data_augmentation()(X_test_img[:10], training=True).numpy()
    _save_sample_images(
        augmentation_preview,
        y_test_img[:10],
        REPORTS_CNN_DIR / "mnist_augmented_sample_images.png",
        "Augmented MNIST Sample Images",
    )

    test_predictions = np.argmax(cnn_models["with_augmentation"].predict(X_test_img, verbose=0), axis=1)
    confusion = confusion_matrix(y_test_img, test_predictions, labels=np.arange(10))
    confusion_display = ConfusionMatrixDisplay(confusion_matrix=confusion, display_labels=np.arange(10))
    confusion_display.plot(cmap="Blues", values_format="d")
    plt.title("MNIST CNN Confusion Matrix")
    plt.tight_layout()
    plt.savefig(REPORTS_CNN_DIR / "mnist_confusion_matrix.png", dpi=200)
    plt.close()

    cnn_plots = plot_training_curves(cnn_histories["with_augmentation"], "CNN_Augmented", REPORTS_CNN_DIR)
    print(f"\nCNN Training Curves Saved: {cnn_plots}")

    cnn_model_path = MODELS_DL_DIR / "cnn_model.keras"
    cnn_models["with_augmentation"].save(cnn_model_path)
    print(f"CNN Model saved to: {cnn_model_path}")

    # Reusable CNN Inference Test
    sample_img = X_test_img[0]
    cnn_pred = predict_image(cnn_models["with_augmentation"], sample_img)
    print(
        f"CNN Sample Prediction: Digit={cnn_pred['predicted_class']}, "
        f"True={int(y_test_img[0])}, Confidence={cnn_pred['confidence']}"
    )

    print("\n====================================")
    print("Phase 4 Deep Learning Pipeline completed successfully.")
    print("Reports & Saved Models saved under reports/deep_learning/ and models/deep_learning/")
    print("====================================")


if __name__ == "__main__":
    run_deep_learning_pipeline()
