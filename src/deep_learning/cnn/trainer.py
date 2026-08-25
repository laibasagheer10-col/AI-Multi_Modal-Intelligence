from typing import Dict, Any, Tuple
import pandas as pd
import numpy as np
import tensorflow as tf
from src.deep_learning.cnn.model import build_cnn_model
from src.deep_learning.cnn.augmentation import build_data_augmentation


def train_cnn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    use_augmentation: bool = False,
    epochs: int = 15,
    batch_size: int = 32,
) -> Tuple[tf.keras.Model, Dict[str, list]]:
    """
    Trains CNN model with optional Data Augmentation.
    """
    input_shape = X_train.shape[1:]
    num_classes = int(np.max(y_train)) + 1

    base_model = build_cnn_model(input_shape=input_shape, num_classes=num_classes)

    if use_augmentation:
        augmentation_layer = build_data_augmentation()
        inputs = tf.keras.Input(shape=input_shape)
        x = augmentation_layer(inputs)
        outputs = base_model(x)
        model = tf.keras.Model(inputs=inputs, outputs=outputs)
        model.compile(
            optimizer=base_model.optimizer,
            loss=base_model.loss,
            metrics=["accuracy"],
        )
    else:
        model = base_model

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        verbose=0,
    )

    return model, history.history


def compare_cnn_augmentation(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    epochs: int = 15,
    batch_size: int = 128,
) -> Tuple[pd.DataFrame, Dict[str, tf.keras.Model], Dict[str, Dict[str, list]]]:
    """
    Required Step 12: Trains Model A (Without Augmentation) VS Model B (With Augmentation).
    """
    models = {}
    histories = {}
    results = []

    # Model A: Without Augmentation
    print("Training Model A (Without Augmentation)...")
    model_a, hist_a = train_cnn(
        X_train, y_train, X_val, y_val,
        use_augmentation=False, epochs=epochs, batch_size=batch_size,
    )
    loss_a, acc_a = model_a.evaluate(X_test, y_test, verbose=0)

    models["no_augmentation"] = model_a
    histories["no_augmentation"] = hist_a

    results.append({
        "Experiment": "Model A (Without Augmentation)",
        "Augmentation": "No",
        "Train_Accuracy": round(float(hist_a["accuracy"][-1]), 4),
        "Val_Accuracy": round(float(hist_a["val_accuracy"][-1]), 4),
        "Test_Accuracy": round(float(acc_a), 4),
        "Train_Loss": round(float(hist_a["loss"][-1]), 4),
        "Val_Loss": round(float(hist_a["val_loss"][-1]), 4),
        "Test_Loss": round(float(loss_a), 4),
        "Notes": "Baseline training",
    })

    # Model B: With Augmentation
    print("Training Model B (With Augmentation)...")
    model_b, hist_b = train_cnn(
        X_train, y_train, X_val, y_val,
        use_augmentation=True, epochs=epochs, batch_size=batch_size,
    )
    loss_b, acc_b = model_b.evaluate(X_test, y_test, verbose=0)

    models["with_augmentation"] = model_b
    histories["with_augmentation"] = hist_b

    results.append({
        "Experiment": "Model B (With Augmentation)",
        "Augmentation": "Yes (Rotation, Zoom, Translation)",
        "Train_Accuracy": round(float(hist_b["accuracy"][-1]), 4),
        "Val_Accuracy": round(float(hist_b["val_accuracy"][-1]), 4),
        "Test_Accuracy": round(float(acc_b), 4),
        "Train_Loss": round(float(hist_b["loss"][-1]), 4),
        "Val_Loss": round(float(hist_b["val_loss"][-1]), 4),
        "Test_Loss": round(float(loss_b), 4),
        "Notes": "Improved generalization against overfitting",
    })

    comp_df = pd.DataFrame(results)
    return comp_df, models, histories
