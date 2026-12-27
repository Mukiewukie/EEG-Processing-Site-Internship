"""The convolutional models used by the training page."""

from typing import Tuple

import tensorflow as tf
from tensorflow.keras.layers import (
    BatchNormalization,
    Conv1D,
    Conv2D,
    Dense,
    Dropout,
    GlobalAveragePooling1D,
    GlobalAveragePooling2D,
    Input,
    MaxPooling1D,
    MaxPooling2D,
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam


def build_1d_cnn(
    input_shape: Tuple[int, int], n_classes: int, learning_rate: float = 1e-3
) -> tf.keras.Model:
    """Build the 1D CNN for a time-by-channel input array."""
    model = Sequential([
        Input(shape=input_shape),
        Conv1D(32, kernel_size=3, activation="relu", padding="same"),
        BatchNormalization(),
        Conv1D(32, kernel_size=3, activation="relu", padding="same"),
        MaxPooling1D(2),
        Dropout(0.2),
        Conv1D(64, kernel_size=3, activation="relu", padding="same"),
        BatchNormalization(),
        Conv1D(64, kernel_size=3, activation="relu", padding="same"),
        MaxPooling1D(2),
        Dropout(0.3),
        Conv1D(128, kernel_size=3, activation="relu", padding="same"),
        BatchNormalization(),
        GlobalAveragePooling1D(),
        Dense(256, activation="relu"),
        Dropout(0.4),
        Dense(128, activation="relu"),
        Dropout(0.4),
        Dense(n_classes, activation="softmax"),
    ])
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_simple_2d_cnn(
    input_shape: Tuple[int, int, int], n_classes: int, learning_rate: float = 1e-3
) -> tf.keras.Model:
    """Build the 2D CNN for 64 by 64 spectrogram images."""
    model = Sequential([
        Input(shape=input_shape),
        Conv2D(32, (3, 3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.2),
        Conv2D(64, (3, 3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.3),
        Conv2D(128, (3, 3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        GlobalAveragePooling2D(),
        Dense(256, activation="relu"),
        Dropout(0.5),
        Dense(n_classes, activation="softmax"),
    ])
    model.compile(
        optimizer=Adam(learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
