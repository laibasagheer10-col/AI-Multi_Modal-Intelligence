import io
from typing import List, Dict, Any, Optional
import tensorflow as tf
from tensorflow.keras import Sequential, Input
from tensorflow.keras.layers import Dense, Dropout, LeakyReLU, ELU
import pandas as pd


SUPPORTED_ACTIVATIONS = ["relu", "sigmoid"]
SUPPORTED_OPTIMIZERS = ["adam", "sgd"]


def get_optimizer(optimizer_name: str, learning_rate: float = 0.001) -> tf.keras.optimizers.Optimizer:
    """
    Instantiates a Keras Optimizer matching the user's selected algorithm and learning rate.
    """
    name = str(optimizer_name).lower().strip()
    lr = max(1e-7, float(learning_rate))
    
    if name == "sgd":
        return tf.keras.optimizers.SGD(learning_rate=lr)
    return tf.keras.optimizers.Adam(learning_rate=lr)


def build_custom_ann_model(
    input_dim: int,
    hidden_layers: List[Dict[str, Any]],
    output_dim: int = 1,
    output_activation: str = "sigmoid",
    optimizer_name: str = "adam",
    learning_rate: float = 0.001,
    problem_type: str = "classification",
) -> tf.keras.Model:
    """
    Dynamically constructs and compiles a Keras Sequential model based on user-defined layer configurations.
    Does NOT hardcode any architecture.
    """
    model = Sequential()
    model.add(Input(shape=(input_dim,)))

    for layer_cfg in hidden_layers:
        neurons = max(1, int(layer_cfg.get("neurons", 64)))
        act = str(layer_cfg.get("activation", "relu")).lower().strip()
        dropout = max(0.0, min(0.9, float(layer_cfg.get("dropout", 0.0))))

        if act == "leaky_relu":
            model.add(Dense(neurons))
            model.add(LeakyReLU(negative_slope=0.2))
        elif act == "elu":
            model.add(Dense(neurons))
            model.add(ELU(alpha=1.0))
        else:
            model.add(Dense(neurons, activation=act))

        if dropout > 0.0:
            model.add(Dropout(dropout))

    # Output Layer
    out_act = str(output_activation).lower().strip()
    model.add(Dense(output_dim, activation=out_act))

    # Optimizer
    opt = get_optimizer(optimizer_name, learning_rate=learning_rate)

    # Loss & Metrics
    if problem_type.lower() == "classification":
        if output_dim == 1 and out_act == "sigmoid":
            loss = "binary_crossentropy"
            metrics = ["accuracy"]
        else:
            loss = "sparse_categorical_crossentropy"
            metrics = ["accuracy"]
    else:
        loss = "mean_squared_error"
        metrics = ["mae", "mse"]

    model.compile(optimizer=opt, loss=loss, metrics=metrics)
    return model


def calculate_architecture_table(
    input_dim: int,
    hidden_layers: List[Dict[str, Any]],
    output_dim: int,
    output_activation: str,
) -> pd.DataFrame:
    """
    Computes exact parameter counts (Weights + Biases) for each layer before and after model compilation.
    """
    rows = []
    prev_dim = input_dim

    # Input layer
    rows.append({
        "Layer #": 0,
        "Layer Name": "Input Layer",
        "Layer Type": "Input",
        "Neurons / Shape": prev_dim,
        "Activation": "—",
        "Parameters": 0,
    })

    total_params = 0
    for idx, h_cfg in enumerate(hidden_layers, start=1):
        neurons = max(1, int(h_cfg.get("neurons", 64)))
        act = str(h_cfg.get("activation", "relu")).upper()
        # Weights = prev_dim * neurons, Biases = neurons
        params = (prev_dim * neurons) + neurons
        total_params += params
        rows.append({
            "Layer #": idx,
            "Layer Name": f"Hidden Layer {idx}",
            "Layer Type": "Dense",
            "Neurons / Shape": neurons,
            "Activation": act,
            "Parameters": params,
        })
        prev_dim = neurons

    # Output layer
    out_params = (prev_dim * output_dim) + output_dim
    total_params += out_params
    rows.append({
        "Layer #": len(hidden_layers) + 1,
        "Layer Name": "Output Layer",
        "Layer Type": "Dense",
        "Neurons / Shape": output_dim,
        "Activation": str(output_activation).upper(),
        "Parameters": out_params,
    })

    return pd.DataFrame(rows)


def get_keras_model_summary_text(model: tf.keras.Model) -> str:
    """
    Extracts the official Keras model.summary() string table.
    """
    stream = io.StringIO()
    model.summary(print_fn=lambda x: stream.write(x + "\n"))
    return stream.getvalue()


def generate_layer_explanations(
    input_dim: int,
    hidden_layers: List[Dict[str, Any]],
    output_dim: int,
    output_activation: str,
    problem_type: str,
) -> List[Dict[str, str]]:
    """
    Generates dynamic educational explanations for each layer based on user architecture.
    """
    explanations = []
    explanations.append({
        "title": "Input Layer",
        "description": f"Receives the {input_dim} numerical and one-hot encoded input features directly from the preprocessed dataset.",
    })

    for idx, layer_cfg in enumerate(hidden_layers, start=1):
        neurons = layer_cfg.get("neurons", 64)
        act = str(layer_cfg.get("activation", "relu")).upper()
        if idx == 1:
            desc = f"First hidden layer with {neurons} neurons using {act} activation. Learns initial non-linear representations and linear combinations of input features."
        elif idx == len(hidden_layers):
            desc = f"Final hidden dense layer with {neurons} neurons using {act} activation. Synthesizes abstract high-level feature representations before feeding the output layer."
        else:
            desc = f"Intermediate dense layer with {neurons} neurons using {act} activation. Learns deeper feature transformations and non-linear patterns."
        explanations.append({
            "title": f"Hidden Layer {idx} ({neurons} Neurons, {act})",
            "description": desc,
        })

    if problem_type.lower() == "classification":
        if output_dim == 1:
            out_desc = "Single output neuron with Sigmoid activation. Outputs a probability between 0.0 and 1.0 representing the positive binary class likelihood."
        else:
            out_desc = f"{output_dim} output neurons with Softmax activation. Normalizes raw output logits into a multi-class probability distribution summing to 1.0."
    else:
        out_desc = "Single output neuron with Linear activation. Directly outputs the continuous numerical prediction for the regression target."

    explanations.append({
        "title": f"Output Layer ({output_dim} Neuron{'s' if output_dim > 1 else ''}, {str(output_activation).upper()})",
        "description": out_desc,
    })

    return explanations


# Keep legacy build_ann_model for backwards compatibility
def build_ann_model(
    input_dim: int,
    output_dim: int = 1,
    hidden_units: list = [64, 32],
    dropout_rate: float = 0.2,
    activation: str = "relu",
    output_activation: str = "sigmoid",
    learning_rate: float = 0.001,
    optimizer_name: str = "adam",
) -> tf.keras.Model:
    hidden_layers = [{"neurons": u, "activation": activation, "dropout": dropout_rate} for u in hidden_units]
    return build_custom_ann_model(
        input_dim=input_dim,
        hidden_layers=hidden_layers,
        output_dim=output_dim,
        output_activation=output_activation,
        optimizer_name=optimizer_name,
        learning_rate=learning_rate,
    )
