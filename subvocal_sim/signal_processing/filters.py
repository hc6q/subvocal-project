"""
Digital filters for subvocal signal processing.

Provides:
- Butterworth low-pass, high-pass, band-pass, band-stop
- Notch filter for line-frequency removal (e.g., 50/60 Hz)
- Simple resampling (using scipy.signal.resample)
"""

from typing import Tuple

import numpy as np
from scipy import signal


def butterworth_filter(
    order: int,
    cutoff_freq: float,
    fs: float,
    btype: str = "lowpass",
) -> Tuple[np.ndarray, np.ndarray]:
    """Design a Butterworth filter.

    Returns (b, a) coefficients that can be used with `scipy.signal.lfilter`.

    Parameters
    ----------
    order : int
        Filter order (e.g., 4).
    cutoff_freq : float
        Cut-off frequency in Hz.
    fs : float
        Sampling frequency in Hz.
    btype : {"lowpass", "highpass", "bandpass", "bandstop"}
        Filter type.

    Returns
    -------
    b, a : tuple of np.ndarrays
        Filter numerator (b) and denominator (a) coefficients.
    """
    nyquist = 0.5 * fs
    normalized_cutoff = cutoff_freq / nyquist
    b, a = signal.butter(order, normalized_cutoff, btype=btype, analog=False)
    return b, a


def apply_filter(
    signal_data: np.ndarray,
    order: int,
    cutoff_freq: float,
    fs: float,
    btype: str = "lowpass",
) -> np.ndarray:
    """Apply a Butterworth filter to a signal.

    Parameters
    ----------
    signal_data : np.ndarray
        Input 1-D signal.
    order : int
        Filter order.
    cutoff_freq : float
        Cut-off frequency Hz.
    fs : float
        Sampling rate Hz.
    btype : str
        Filter type.

    Returns
    -------
    filtered : np.ndarray
        Output signal same length as input.
    """
    b, a = butterworth_filter(order, cutoff_freq, fs, btype)
    filtered = signal.lfilter(b, a, signal_data)
    return filtered


def notch_filter(
    signal_data: np.ndarray,
    fs: float,
    freq_hz: float = 60.0,
    q: float = 30.0,
) -> np.ndarray:
    """Apply a notch filter to remove a specific frequency (default 60 Hz mains hum).

    Uses a second-order IIR notch (biquad) placed at the target frequency.

    Parameters
    ----------
    signal_data : np.ndarray
        Input signal.
    fs : float
        Sampling frequency.
    freq_hz : float
        Frequency to suppress.
    q : float
        Quality factor; higher = narrower notch.

    Returns
    -------
    filtered : np.ndarray
        Signal with the notch frequency attenuated.
    """
    b, a = signal.notch_filter(freq_hz, q, fs)
    filtered = signal.lfilter(b, a, signal_data)
    return filtered


def resample_signal(
    signal_data: np.ndarray,
    orig_fs: float,
    target_fs: float,
) -> np.ndarray:
    """Resample a signal to a new sampling rate using scipy resample (frequency domain).

    Parameters
    ----------
    signal_data : np.ndarray
        Input 1-D signal.
    orig_fs : float
        Original sampling rate.
    target_fs : float
        Desired sampling rate.

    Returns
    -------
    resampled : np.ndarray
        Signal at target_fs length.
    """
    n_target = int(len(signal_data) * target_fs / orig_fs)
    resampled = signal.resample(signal_data, n_target)
    return resampled