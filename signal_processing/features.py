"""
Feature extraction for subvocal signal processing.

Provides:
- Simplified MFCC computation (without librosa, using numpy/scipy STFT)
- Spectrogram computation
- Temporal features: energy in bands, zero-crossing rate, spectral centroid, rolloff
"""

import numpy as np
from scipy import signal


def _stft(signal_data: np.ndarray, fs: int, nperseg: int = 256) -> np.ndarray:
    """Compute magnitude STFT, returning shape (n_freq, n_time)."""
    f, t, Z = signal.stft(signal_data, fs=fs, window='hanning', nperseg=nperseg, noverlap=nperseg//2)
    return np.abs(Z)


def compute_spectrogram(signal_data: np.ndarray, fs: int, nperseg: int = 256) -> Tuple[np.ndarray, np.ndarray]:
    """Return magnitude spectrogram (frequency x time) and frequency vector.

    Parameters
    ----------
    signal_data : np.ndarray
        1-D time series.
    fs : int
        Sampling rate.
    nperseg : int
        STFT segment length.

    Returns
    -------
    S : np.ndarray, shape (n_freq, n_time)
        Magnitude spectrogram.
    f : np.ndarray
        Frequency bins.
    """
    f, t, S = signal.stft(signal_data, fs=fs, window='hann', nperseg=nperseg, noverlap=nperseg//2)
    return np.abs(S), f


def extract_mfcc(signal_data: np.ndarray, fs: int, n_mfcc: int = 13, n_fft: int = 512, hop_length: int = None) -> np.ndarray:
    """Simplified MFCC extraction.

    Steps:
    1. STFT -> magnitude
    2. Apply mel filterbank (triangular) approximated by a fixed matrix
    3. Log energy
    4. DCT to obtain coefficients
    5. Return first n_mfcc coefficients (static, no delta/delta-delta).

    Parameters
    ----------
    signal_data : np.ndarray
        1-D audio signal.
    fs : int
        Sampling rate.
    n_mfcc : int
        Number of MFCC coefficients to return.
    n_fft : int
        FFT size for STFT.
    hop_length : int, optional
        Hop size in samples; default = n_fft // 2.

    Returns
    -------
    mfcc : np.ndarray, shape (n_mfcc, n_frames)
        MFCC feature matrix.
    """
    if hop_length is None:
        hop_length = n_fft // 2

    # 1. STFT
    n_frames = (len(signal_data) - n_fft) // hop_length + 1
    frame_indices = np.arange(n_fft)
    magnitudes = np.zeros((n_fft // 2 + 1, n_frames), dtype=float)

    for i in range(n_frames):
        start = i * hop_length
        segment = signal_data[start: start + n_fft]
        # Window and FFT
        windowed = segment * np.hanning(n_fft)
        fft_vals = np.fft.rfft(windowed, n=n_fft)
        mag = np.abs(fft_vals)
        magnitudes[:, i] = mag

    # 2. Mel filterbank approximation (triangular)
    # We'll create a simple mel grid covering the usable frequency range
    n_mel = 24
    mel_max = 2595 * np.log10(1 + (fs / 2) / 700)  # Hertz to mel approx
    mel_min = 0
    mel_points = np.linspace(mel_min, mel_max, n_mel + 2)
    hz_points = 700 * (10 ** (mel_points / 2595) - 1)
    # FFT frequency bins
    freq_bins = np.arange(n_fft // 2 + 1) * (fs / n_fft)
    # Triangle filter bank
    filter_bank = np.zeros((n_mel, len(freq_bins)))
    for m in range(1, n_mel + 1):
        f_left = hz_points[m - 1]
        f_center = hz_points[m]
        f_right = hz_points[m + 1]
        left_idx = np.searchsorted(freq_bins, f_left)
        center_idx = np.searchsorted(freq_bins, f_center)
        right_idx = np.searchsorted(freq_bins, f_right)

        # Rising slope
        for k in range(left_idx, center_idx):
            if freq_bins[k] >= f_left and freq_bins[k] <= f_center:
                filter_bank[m - 1, k] = (freq_bins[k] - f_left) / (freq_bins[center_idx] - f_left)
        # Falling slope
        for k in range(center_idx, right_idx):
            if freq_bins[k] >= f_center and freq_bins[k] <= f_right:
                filter_bank[m - 1, k] = (freq_bins[k] - f_right) / (freq_bins[center_idx] - f_right)

    # Apply filters
    melEnergies = filter_bank @ magnitudes  # shape (n_mel, n_frames)
    # Avoid log(0)
    melEnergies = np.where(melEnergies == 0, np.finfo(float).eps, melEnergies)
    melEnergies = np.log(melEnergies)

    # 3. DCT to get MFCCs (type II, but we use simple type I approximated)
    # Scaling: keep first coefficient (energy) optional; we keep all n_mfcc
    mfcc = np.real(np.fft.idct(melEnergies, type=2, axis=0)[:n_mfcc, :])

    return mfcc


def extract_temporal_features(signal_data: np.ndarray, fs: int) -> dict:
    """Extract a set of temporal / spectral features for classification.

    Features returned:
    - 'zerocrossingrate': mean zero-crossing rate
    - 'spectralcentroid': mean spectral centroid (center of mass)
    - 'spectralrolloff': mean spectral rolloff (frequency below which 95% energy lies)
    - 'band_energies': dict with mean energy in low (0-500), mid (500-2000), high (2000-fs/2) Hz bands

    Parameters
    ----------
    signal_data : np.ndarray
        1-D time series.
    fs : int
        Sampling rate.

    Returns
    -------
    features : dict
        Named features.
    """
    # Zero-crossing rate
    zcr = np.mean(signal.zero_crossings(signal_data, axis=0, threshold=0.0))

    # Spectral features via STFT
    S, f = compute_spectrogram(signal_data, fs, nperseg=512)

    # Spectral centroid (weighted mean frequency)
    total_energy = S.sum(axis=0) + 1e-10
    centroid = np.sum(f[:, np.newaxis] * S, axis=0) / total_energy
    spectral_centroid = np.mean(centroid)

    # Spectral rolloff: frequency below which 95% of the total magnitude lies
    cdf = np.cumsum(S, axis=0) / (S.sum() + 1e-10)
    rolloff_idx = np.searchsorted(cdf.sum(axis=0), 0.95, axis=0)  # per frame
    # Map index to frequency (take mean across frames)
    spectral_rolloff = np.mean(f[rolloff_idx])

    # Band energies
    n_bands = 3
    band_edges = [(0, 500), (500, 2000), (2000, fs / 2)]
    band_energies = {}
    for i, (lo, hi) in enumerate(band_edges):
        mask = (f >= lo) & (f <= hi)
        energy = (S[mask, :] **2).sum(axis=0).mean()  # mean across frames
        band_energies[f"band_{i+1}"] = energy

    features = {
        "zerocrossingrate": float(zcr),
        "spectralcentroid": float(spectral_centroid),
        "spectralrolloff": float(spectral_rolloff),
    }
    features.update(band_energies)
    return features