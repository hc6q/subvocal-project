"""
Final results visualisation.

Plots training/validation accuracy over epochs and the confusion matrix
on the test set.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


def plot_accuracy(history) -> None:
    """Plot training and validation accuracy across epochs.

    Parameters
    ----------
    history : keras.callbacks.History
        History object returned by model.fit.
    """
    plt.figure(figsize=(8, 4))
    plt.plot(history.history.get("accuracy", []), label="Treino")
    plt.plot(history.history.get("val_accuracy", []), label="Validação")
    plt.xlabel("Época")
    plt.ylabel("Acurácia")
    plt.title("Acurácia ao longo das épocas")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> None:
    """Plot a confusion matrix for classification results.

    Parameters
    ----------
    y_true : np.ndarray
        Ground‑truth integer labels.
    y_pred : np.ndarray
        Predicted integer labels (argmax of softmax).
    labels : list[str]
        Names of the classes.
    """
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues")
    ax.set_title("Matriz de Confusão")
    plt.tight_layout()
    plt.show()