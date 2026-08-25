import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout


def build_cnn_model(
    input_shape: tuple = (32, 32, 3),
    num_classes: int = 10,
    learning_rate: float = 0.001,
) -> tf.keras.Model:
    """
    Builds a Convolutional Neural Network (CNN) for image classification.
    Architecture: Conv2D -> MaxPool -> Conv2D -> MaxPool -> Flatten -> Dense -> Output.
    """
    model = Sequential([
        tf.keras.Input(shape=input_shape),
        Conv2D(32, (3, 3), activation="relu", padding="same"),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation="relu", padding="same"),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(64, activation="relu"),
        Dropout(0.3),
        Dense(num_classes, activation="softmax" if num_classes > 1 else "sigmoid"),
    ])

    loss = "sparse_categorical_crossentropy" if num_classes > 1 else "binary_crossentropy"
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

    model.compile(optimizer=optimizer, loss=loss, metrics=["accuracy"])
    return model
