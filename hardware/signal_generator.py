"""
Synthetic signal generator for subvocalization simulation.

Provides:
- Burst syllables (short tone bursts representing phonemes)
- Ambient noise (pink/white, multiple talkers)
- Calibration tones (pure sine sweeps)
"""

import numpy as np


def tone_burst(duration: float, freq: float, sample_rate: int = 16000, amplitude: float = 1.0) -> np.ndarray:
    """Generate a pure sine burst.

    Parameters
    ----------
    duration : float
        Seconds.
    freq : float
        Frequency in Hz.
    sample_rate : int
        Sampling rate.
    amplitude : float
        Peak amplitude (0-1).

    Returns
    -------
    np.ndarray
        Float64 signal.
    """
    n = int(duration * sample_rate)
    t = np.linspace(0, duration, n, endpoint=False)
    return amplitude * np.sin(2 * np.pi * freq * t)


def subvocal_burst(n_phonemes: int = 3, sample_rate: int = 16000, duration_per: float = 0.25) -> np.ndarray:
    """Create a burst of subvocalization syllables.

    Each phoneme is approximated by a different frequency burst.
    """
    freqs = [130, 165, 200, 247]  # E2, E3, G3, A3 approximate phoneme tones
    bursts = []
    for i in range(n_phonemes):
        f = freqs[i % len(freqs)]
        burst = tone_burst(duration_per, f, sample_rate)
        bursts.append(burst)
    return np.concatenate(bursts)


def ambient_noise(
    duration: float,
    sample_rate: int = 16000,
    noise_type: str = "white",
    n_talkers: int = 0,
) -> np.ndarray:
    """Generate ambient noise segment.

    Parameters
    ----------
    duration : float
        Seconds.
    noise_type : {"white", "pink"}
        Type of noise.
    n_talkers : int
        Number of talker streams (simplified as additional band-pass noise).

    Returns
    -------
    np.ndarray
        Float64 noise signal.
    """
    n = int(duration * sample_rate)
    if noise_type == "white":
        noise = np.random.randn(n)
    elif noise_type == "pink":
        # Simple pink noise approximation via filter
        white = np.random.randn(n)
        # recursive filter approximating pink
        pink = np.zeros(n)
        for i in range(1, n):
            pink[i] = 0.9 * pink[i - 1] + white[i]
        noise = pink
    else:
        noise = np.random.randn(n)

    # If talkers, add some modulated components
    for _ in range(n_talkers):
        # simple low-frequency envelope
        freq = np.random.uniform(100, 300)
        t = np.arange(n) / sample_rate
        envelope = 0.5 * np.sin(2 * np.pi * freq * t)
        noise = noise + envelope * np.random.randn(n) * 0.3

    return noise


def calibration_sweep(
    duration: float = 2.0, sample_rate: int = 16000, start_freq: float = 200, end_freq: float = 5000
) -> np.ndarray:
    """Logarithmic frequency sweep for calibration.

    Returns float64 array.
    """
    n = int(duration * sample_rate)
    t = np.linspace(0, duration, n, endpoint=False)
    # log sweep
    chirp = np.sin(np.pi * (end_freq - start_freq) / (duration * np.log(end_freq / start_freq)) * np.log(start_freq + (end_freq - start_freq) * t / duration) ** 2 + np.pi * start_freq * t)
    return chirp