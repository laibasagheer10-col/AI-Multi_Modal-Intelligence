import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import RandomRotation, RandomZoom, RandomTranslation


def build_data_augmentation() -> tf.keras.Model:
    """
    Constructs a Data Augmentation pipeline using Keras Preprocessing Layers.
    Transformations: Rotation, Zoom, Translation.
    """
    data_augmentation = Sequential([
        RandomRotation(0.08),
        RandomZoom(0.08),
        RandomTranslation(0.08, 0.08),
    ])
    return data_augmentation
