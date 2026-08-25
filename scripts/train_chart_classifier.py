import os
import sys
import csv
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

# Ensure UTF-8 output encoding for Windows console
import io
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    except Exception:
        pass

# Set seed for reproducibility
tf.keras.utils.set_random_seed(42)

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

DATA_DIR = BASE_DIR / "data" / "chart_galaxy"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "validation"
TEST_DIR = DATA_DIR / "test"

MODELS_DIR = BASE_DIR / "models" / "chart_classifier"
REPORTS_DIR = BASE_DIR / "reports" / "chart_analysis"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

SELECTED_CLASSES = [
    "alluvial_diagram_plain_chart_01",
    "alluvial_diagram_01_dark",
    "bump_chart_09",
    "bump_chart_13",
    "horizontal_group_bar_chart_03"
]

IMG_SIZE = (224, 224)
BATCH_SIZE = 16

def load_datasets():
    print("Loading datasets...")
    # Loading using image_dataset_from_directory with explicit class names
    train_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        class_names=SELECTED_CLASSES,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int"
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        VAL_DIR,
        class_names=SELECTED_CLASSES,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int"
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        class_names=SELECTED_CLASSES,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False
    )
    return train_ds, val_ds, test_ds

def build_model():
    print("Building model using MobileNetV2 transfer learning...")
    
    # Preprocessing & Data Augmentation Layers
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomRotation(0.05),
        tf.keras.layers.RandomTranslation(0.05, 0.05),
        tf.keras.layers.RandomZoom(0.05),
    ])
    
    # Input layer
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = data_augmentation(inputs)
    
    # Preprocess inputs as MobileNetV2 expects (scales pixels between -1 and 1)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    
    # Base model
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet"
    )
    base_model.trainable = False  # Freeze pretrained backbone
    
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(len(SELECTED_CLASSES), activation="softmax")(x)
    
    model = tf.keras.Model(inputs, outputs)
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model, base_model

def train_and_evaluate():
    train_ds, val_ds, test_ds = load_datasets()
    model, base_model = build_model()
    
    print("\nModel Summary:")
    model.summary()
    
    # Get total parameters
    trainable_count = int(np.sum([tf.size(w).numpy() for w in model.trainable_weights]))
    non_trainable_count = int(np.sum([tf.size(w).numpy() for w in model.non_trainable_weights]))
    print(f"Trainable Params: {trainable_count:,}")
    print(f"Non-Trainable Params: {non_trainable_count:,}")
    
    # Train classification head
    print("\nTraining Stage 1 (Frozen Backbone)...")
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )
    
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=20,
        callbacks=[early_stop]
    )
    
    # Optionally fine-tune if validation loss is stable (Stage 2)
    # Since dataset is tiny, we keep it simple to prevent overfitting.
    
    # Save training history
    history_df = pd.DataFrame(history.history)
    history_df.to_csv(REPORTS_DIR / "chart_training_history.csv", index=False)
    
    # Save curves
    plt.figure(figsize=(7, 4.5))
    plt.plot(history.history["accuracy"], label="Training Accuracy", color="#2a9d8f", linewidth=2)
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy", color="#e76f51", linewidth=2)
    plt.title("Chart Classifier — Accuracy", fontsize=12, fontweight="bold")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "chart_accuracy_curve.png", dpi=200)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    plt.plot(history.history["loss"], label="Training Loss", color="#264653", linewidth=2)
    plt.plot(history.history["val_loss"], label="Validation Loss", color="#e76f51", linewidth=2)
    plt.title("Chart Classifier — Loss", fontsize=12, fontweight="bold")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "chart_loss_curve.png", dpi=200)
    plt.close()
    
    # Save model
    model_path = MODELS_DIR / "chart_classifier.keras"
    model.save(model_path)
    print(f"\nSaved model to: {model_path}")
    
    # Evaluate on test set
    print("\nEvaluating on untouched test set...")
    test_loss, test_acc = model.evaluate(test_ds, verbose=0)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")
    
    # Predictions for confusion matrix and report
    y_true = []
    y_pred = []
    y_prob = []
    
    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(labels.numpy())
        y_pred.extend(np.argmax(preds, axis=1))
        y_prob.extend(preds)
        
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_prob = np.array(y_prob)
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=range(len(SELECTED_CLASSES)))
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt="d", 
        cmap="Blues", 
        xticklabels=SELECTED_CLASSES, 
        yticklabels=SELECTED_CLASSES
    )
    plt.title("Confusion Matrix on Test Set", fontsize=12, fontweight="bold")
    plt.xlabel("Predicted Class")
    plt.ylabel("True Class")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "chart_confusion_matrix.png", dpi=200)
    plt.close()
    
    # Classification Report
    report_dict = classification_report(
        y_true, 
        y_pred, 
        target_names=SELECTED_CLASSES, 
        output_dict=True,
        labels=range(len(SELECTED_CLASSES)),
        zero_division=0
    )
    report_df = pd.DataFrame(report_dict).transpose()
    report_df.to_csv(REPORTS_DIR / "chart_classification_report.csv", index=True)
    
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=SELECTED_CLASSES, zero_division=0))
    
    # Generate Inference test report on test split
    print("\nRunning inference test on test split...")
    test_filepaths = []
    metadata_csv_path = DATA_DIR / "metadata.csv"
    if metadata_csv_path.exists():
        metadata_df = pd.read_csv(metadata_csv_path)
        test_df = metadata_df[metadata_df["split"] == "test"]
        # Make sure they are in the correct order as loaded by the dataset (sorted alphabetically by filepath)
        test_df = test_df.sort_values(by="chart_id")
        test_filepaths = test_df["filepath"].tolist()
        test_ids = test_df["chart_id"].tolist()
        
    predictions_record = []
    for i in range(len(y_true)):
        actual_name = SELECTED_CLASSES[y_true[i]]
        pred_name = SELECTED_CLASSES[y_pred[i]]
        conf = float(y_prob[i][y_pred[i]])
        correct = "YES" if actual_name == pred_name else "NO"
        
        path_val = test_filepaths[i] if i < len(test_filepaths) else "unknown"
        predictions_record.append({
            "image": path_val,
            "actual_class": actual_name,
            "predicted_class": pred_name,
            "confidence": f"{conf:.4f}",
            "correct": correct
        })
        
    predictions_df = pd.DataFrame(predictions_record)
    predictions_csv_path = REPORTS_DIR / "sample_predictions.csv"
    predictions_df.to_csv(predictions_csv_path, index=False)
    print(f"Saved sample predictions to: {predictions_csv_path}")

if __name__ == "__main__":
    train_and_evaluate()
