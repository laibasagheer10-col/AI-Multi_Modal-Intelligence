from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


def plot_training_curves(
    history: dict,
    model_name: str,
    output_dir: Path,
) -> dict:
    """
    Renders and saves Training vs. Validation Loss and Accuracy curves.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_plots = {}

    epochs = range(1, len(history.get("loss", [])) + 1)

    # 1. Accuracy Curve
    if "accuracy" in history and "val_accuracy" in history:
        plt.figure(figsize=(7, 4.5))
        plt.plot(epochs, history["accuracy"], label="Training Accuracy", color="#2a9d8f", linewidth=2)
        plt.plot(epochs, history["val_accuracy"], label="Validation Accuracy", color="#e76f51", linewidth=2)
        plt.title(f"{model_name} — Training vs. Validation Accuracy", fontsize=12, fontweight="bold")
        plt.xlabel("Epochs", fontsize=10)
        plt.ylabel("Accuracy", fontsize=10)
        plt.legend(loc="lower right")
        acc_path = output_dir / f"{model_name.lower().replace(' ', '_')}_accuracy_curve.png"
        plt.savefig(acc_path, dpi=300)
        plt.close()
        saved_plots["accuracy_curve"] = str(acc_path)

    # 2. Loss Curve
    if "loss" in history and "val_loss" in history:
        plt.figure(figsize=(7, 4.5))
        plt.plot(epochs, history["loss"], label="Training Loss", color="#264653", linewidth=2)
        plt.plot(epochs, history["val_loss"], label="Validation Loss", color="#e76f51", linewidth=2)
        plt.title(f"{model_name} — Training vs. Validation Loss", fontsize=12, fontweight="bold")
        plt.xlabel("Epochs", fontsize=10)
        plt.ylabel("Loss", fontsize=10)
        plt.legend(loc="upper right")
        loss_path = output_dir / f"{model_name.lower().replace(' ', '_')}_loss_curve.png"
        plt.savefig(loss_path, dpi=300)
        plt.close()
        saved_plots["loss_curve"] = str(loss_path)

    return saved_plots
