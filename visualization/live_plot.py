"""
Live visualisation for subvocalisation simulation.

Displays two sub‑plots updated in real time:
    1. Spectrogram of the captured signal (frequency vs time).
    2. Bar chart of the current classification probabilities (four classes).

Usage
-----
from visualization.live_plot import LivePlot

plotter = LivePlot()
plotter.update(spec_array, probs_array)   # call from the main loop
"""

import numpy as np
import matplotlib.pyplot as plt


class LivePlot:
    """Real‑time plotter for subvocalisation signals and predictions."""

    def __init__(self, figsize: tuple[int, int] = (10, 6)):
        self.fig, (self.ax_spec, self.ax_bar) = plt.subplots(2, 1, figsize=figsize,
                                                                 sharex=True)
        self.fig.tight_layout(pad=3.0)

        # Spectrogram placeholders
        self.spec_img = self.ax_spec.imshow(
            np.zeros((100, 100)), aspect="auto", origin="lower", cmap="hot"
        )
        self.ax_spec.set_ylabel("Frequency (bins)")
        self.ax_spec.set_title("Sinal captado – espectrograma")

        # Probability bar plot
        self.labels = ["Silêncio", "Palavra", "Ruído", "Subvocalização"]
        self.bars = self.ax_bar.bar(range(len(self.labels)), np.zeros(len(self.labels)),
                                     color=["#4c4c4c"] * len(self.labels))
        self.ax_bar.set_ylim(0, 1)
        self.ax_bar.set_ylabel("Probabilidade")
        self.ax_bar.set_title("Classificação")
        self.ax_bar.set_xticks(range(len(self.labels)))
        self.ax_bar.set_xticklabels(self.labels, rotation=15, ha="right")

        # Internal buffer for spectrogram (last N frames)
        self.spec_buffer = None
        self._initialized = False

    def update(self, signal: np.ndarray, probs: np.ndarray) -> None:
        """Update the live plots with a new signal segment and probabilities.

        Parameters
        ----------
        signal : np.ndarray
            1‑D time‑domain signal (float) captured from the microphone.
        probs : np.ndarray
            1‑D array of length 4 with classification probabilities (sum ≈ 1).
        """
        # Update spectrogram buffer
        from signal_processing.features import compute_spectrogram

        spec, _ = compute_spectrogram(signal, 16000, nperseg=128)
        # Normalise to 0‑1 for display
        spec_norm = (spec - spec.min()) / (spec.max() - spec.min() + 1e-9)
        if self.spec_buffer is None:
            self.spec_buffer = spec_norm
        else:
            # stack horizontally, keep last 200 time frames
            if self.spec_buffer.shape[1] >= 200:
                self.spec_buffer = self.spec_buffer[:, 1:]
            self.spec_buffer = np.hstack([self.spec_buffer, spec_norm[:, -1:]])

        # Update image data
        if not self._initialized:
            # Initialise image with correct shape
            target_freq, target_time = 128, 200
            if self.spec_buffer.shape[0] != target_freq or self.spec_buffer.shape[1] != target_time:
                # resize by simple replication/trim
                pass
            self.spec_img.set_data(self.spec_buffer)
            self._initialized = True
        else:
            self.spec_img.set_data(self.spec_buffer)

        # Update probability bars
        for bar, p in zip(self.bars, probs):
            bar.set_height(float(p))
            # colour mapping: highest prob green, others gray
            if bar == max(self.bars, key=lambda b: b.get_height()):
                bar.set_color("#6ab04c")
            else:
                bar.set_color("#cccccc")

        # Redraw
        self.fig.canvas.draw_idle()
        plt.pause(0.01)  # tiny pause to allow figure events

    def show(self) -> None:
        """Blocking show – keep the window open."""
        plt.show()