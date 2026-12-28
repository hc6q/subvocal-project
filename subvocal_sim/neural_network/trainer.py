"""
Trainer for the SubvocalClassifier.

Provides the ``train_model`` function that runs an epoch loop,
validates on a hold‑out set, saves the best checkpoint (by validation
accuracy), and supports early stopping with patience.

Typical usage::

    from neural_network.model import SubvocalClassifier
    from neural_network.trainer import train_model
    from neural_network.data_generator import generate_synthetic_dataset

    model = SubvocalClassifier(n_classes=4, input_type="spectrogram")
    (x_train, y_train), (x_valid, y_valid), (x_test, y_test) = \
        generate_synthetic_dataset(n_samples=5000)
    history = train_model(
        model, (x_train, y_train), (x_valid, y_valid),
        epochs=20, batch_size=32,
    )
"""

import os
import numpy as np
from tensorflow import keras
from tensorflow.keras import callbacks


def train_model(
    model: keras.Model,
    train_data: tuple[np.ndarray, np.ndarray],
    valid_data: tuple[np.ndarray, np.ndarray],
    epochs: int = 20,
    batch_size: int = 32,
    patience: int = 5,
    model_path: str = "subvocal_best.h5",
) -> keras.callbacks.History:
    """Train the model with early stopping and checkpointing.

    Parameters
    ----------
    model : keras.Model
        Uncompiled or compiled SubvocalClassifier instance.
    train_data : tuple of (x, y)
        Training features and integer labels (sparse).
    valid_data : tuple of (x, y)
        Validation features and labels.
    epochs : int
        Maximum number of epochs.
    batch_size : int
        Mini‑batch size.
    patience : int
        Early‑stopping patience (epochs without improvement).
    model_path : str
        Filepath to save the best model weights.

    Returns
    -------
    history : keras.callbacks.History
        Training history object containing loss, accuracy and validation metrics.
    """
    # Compile (idempotent – re‑compiling is safe)
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    # Callbacks
    ckpt = callbacks.ModelCheckpoint(
        model_path,
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1,
    )
    early = callbacks.EarlyStopping(
        monitor="val_loss",
        patience=patience,
        restore_best_weights=True,
        mode="min",
        verbose=1,
    )

    callbacks_list = [ckpt, early]

    # Compile before fit (idempotent)
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    # Train
    history = model.fit(
        train_data[0],
        train_data[1],
        validation_data=(valid_data[0], valid_data[1]),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks_list,
        verbose=1,
    )
    return history