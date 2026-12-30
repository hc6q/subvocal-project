"""
Neural network architecture for subvocal classification.

Defines SubvocalClassifier – a small CNN/LSTM model that accepts either
a spectrogram image (128×128) or a sequence of MFCC vectors (13×T) and
outputs a softmax distribution over the four classes:
    0: silêncio
    1: palavra
    2: ruído
    3: subvocalização
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


class SubvocalClassifier(keras.Model):
    """CNN-LSTM classifier for subvocalisation signals.

    Two input modes (selected via ``input_type``):
        - ``'spectrogram'``: 4‑D tensor (batch, 128, 128, 1)
        - ``'mfcc'``: 3‑D tensor   (batch, 13, T) where T varies per sample

    The architecture consists of:
        - Conv2D branches (if spectrogram) or TimeDistributed Dense (if MFCC)
        - LSTM layer for temporal modelling
        - Dense classifier head with dropout
    """

    def __init__(
        self,
        n_classes: int = 4,
        input_type: str = "spectrogram",
        conv_filters: int = 32,
        lstm_units: int = 64,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.n_classes = n_classes
        self.input_type = input_type

        if input_type == "spectrogram":
            # Expect shape (None, 128, 128, 1)
            self.input_layer = layers.Input(shape=(128, 128, 1))
            # Conv block 1
            x = layers.Conv2D(conv_filters, 3, activation="relu", padding="same")(self.input_layer)
            x = layers.MaxPooling2D(2)(x)  # 64x64
            # Conv block 2
            x = layers.Conv2D(conv_filters * 2, 3, activation="relu", padding="same")(x)
            x = layers.MaxPooling2D(2)(x)  # 32x32
            # Flatten
            x = layers.Flatten()(x)
            x = layers.Dense(128, activation="relu")(x)
            x = layers.Dropout(dropout)(x)
            # LSTM not needed after flatten, but we keep a small recurrent for consistency;
            # instead we just go to dense.
            output = layers.Dense(n_classes, activation="softmax")(x)

        elif input_type == "mfcc":
            # Expect shape (None, 13, None) – variable time steps
            # Use TimeDistributed dense to extract per-frame features, then LSTM
            self.input_layer = layers.Input(shape=(13, None))  # (batch, 13, T)
            # Process each timestep with a dense layer
            x = layers.TimeDistributed(layers.Dense(32, activation="relu"))(self.input_layer)
            # LSTM over the sequence
            x = layers.LSTM(lstm_units, dropout=dropout, recurrent_dropout=dropout)(x)
            output = layers.Dense(n_classes, activation="softmax")(x)
        else:
            raise ValueError("input_type must be 'spectrogram' or 'mfcc'")

        self.model = keras.Model(inputs=self.input_layer, outputs=output)

    def call(self, inputs, training=False):
        return self.model(inputs, training=training)

    def summary(self):
        self.model.summary()