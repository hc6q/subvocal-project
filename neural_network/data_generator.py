"""
Synthetic dataset generator for subvocalisation simulation.

Creates balanced labelled samples for the four classes:
    0: silêncio (ruído apenas)
    1: palavra (burst de subvocalização)
    2: ruído (ruído ambiental)
    3: subvocalização + ruído de fundo

Each sample is a 1‑second excerpt at the target sample_rate, and the returned
features are magnitude spectrograms resized to 128×128 (compatible with the
``SubvocalClassifier`` ``input_type='spectrogram'``).

The function returns train/validation/test splits (80/10/10 by default).
"""

import numpy as np
import warnings
from signal_processing.features import compute_spectrogram, extract_mfcc
from hardware.signal_generator import subvocal_burst, ambient_noise
from physics.table_vibration import TableVibration

SAMPLE_RATE = 16000
DURATION = 1.0  # seconds per sample


def _pad_or_truncate_spec(spec: np.ndarray, target_size: tuple[int, int] = (128, 128)) -> np.ndarray:
    """Resize spectrogram to target size by padding or centre cropping.

    Parameters
    ----------
    spec : np.ndarray, shape (freq_bins, time_frames)
    target_size : tuple
        (freq_target, time_target)

    Returns
    -------
    np.ndarray shape target_size, values in [0, 1] after normalisation.
    """
    freq_frames = spec.shape
    target_freq, target_time = target_size

    # If shapes match, just normalise
    if freq_frames == (target_freq, target_time):
        return spec / (spec.max() + 1e-9)

    # Otherwise, pad or crop each dimension
    def _pad_or_crop(arr, target, axis):
        cur = arr.shape[axis]
        if cur >= target:
            # centre crop
            start = (cur - target) // 2
            slices = [slice(None)] * arr.ndim
            slices[axis] = slice(start, start + target)
            return arr[tuple(slices)]
        else:
            # pad with zeros
            pads = [0, 0] * arr.ndim
            pads[axis * 2 + 1] = target - cur
            # numpy pad format (before, after) for each axis
            npad = [(0, 0) for _ in range(arr.ndim)]
            npad[axis] = (0, target - cur)
            return np.pad(arr, npad, mode='constant')

    # We'll handle 2‑D by applying per axis
    result = spec
    # axis 0 (frequency)
    result = _pad_or_crop(result, target_freq, axis=0)
    # axis 1 (time)
    result = _pad_or_crop(result, target_time, axis=1)

    # normalise to [0,1]
    result = result / (result.max() + 1e-9)
    return result


def _make_sample(label: int, additional_noise: bool = False) -> tuple[np.ndarray, int]:
    """Generate a single 1‑second sample for the given class label.

    Parameters
    ----------
    label : int
        0 = silence, 1 = word, 2 = ambient noise, 3 = subvocal + noise
    additional_noise : bool
        If True and label==1, also mix ambient noise (used only for label 3 normally).

    Returns
    -------
    spectrogram : np.ndarray, shape (128, 128)
        Normalised magnitude spectrogram.
    lbl : int
        Same label (redundant, kept for clarity).
    """
    # Generate raw time‑domain signal
    if label == 0:
        # Silence: just noise at very low level
        sig = ambient_noise(DURATION, SAMPLE_RATE, noise_type="white", n_talkers=0)
        # Scale down to approximate –30 dBFS
        sig = sig * 0.0316  # ~ -30 dBFS
    elif label == 1:
        # Burst of subvocalisation (phoneme series)
        sig = subvocal_burst(n_phonemes=3, sample_rate=SAMPLE_RATE, duration_per=0.25)
        # Normalise to peak 1
        if np.max(np.abs(sig)) > 0:
            sig = sig / np.max(np.abs(sig))
        # Optional slight attenuation
        sig = sig * 0.8
    elif label == 2:
        # Ambient noise (ventilator / traffic)
        sig = ambient_noise(DURATION, SAMPLE_RATE, noise_type="pink", n_talkers=2)
        # Scale to peak ~1
        if np.max(np.abs(sig)) > 0:
            sig = sig / np.max(np.abs(sig))
    else:
        # label == 3 : subvocal burst + background noise
        sig_clean = subvocal_burst(n_phonemes=3, sample_rate=SAMPLE_RATE, duration_per=0.25)
        if np.max(np.abs(sig_clean)) > 0:
            sig_clean = sig_clean / np.max(np.abs(sig_clean))
        # Ensure both signals are exactly DURATION seconds long
        n_target = int(DURATION * SAMPLE_RATE)
        if len(sig_clean) < n_target:
            sig_clean = np.pad(sig_clean, (0, n_target - len(sig_clean)))
        else:
            sig_clean = sig_clean[:n_target]

        # Mix with pink noise (ventilator-like)
        bg = ambient_noise(DURATION, SAMPLE_RATE, noise_type="pink", n_talkers=1)
        # bg length should already be n_target, but ensure
        if len(bg) < n_target:
            bg = np.pad(bg, (0, n_target - len(bg)))
        else:
            bg = bg[:n_target]
        # Mix at -10 dB SNR relative to clean
        # Compute RMS
        rms_clean = np.sqrt(np.mean(sig_clean ** 2))
        rms_bg = np.sqrt(np.mean(bg ** 2))
        # Desired SNR 10 dB -> clean / bg = 10^(10/20) ≈ 3.16
        mix_factor = rms_clean / (3.16 * rms_bg) if rms_bg > 0 else 1.0
        sig = sig_clean + bg * mix_factor
        # Clip
        sig = np.clip(sig, -1, 1)

    # Compute magnitude spectrogram
    S, _ = compute_spectrogram(sig, SAMPLE_RATE, nperseg=256)  # shape (freq, time)

    # Resize/pad to 128x128 and normalise
    spec_resized = _pad_or_truncate_spec(S, target_size=(128, 128))

    return spec_resized, label


def generate_synthetic_dataset(
    n_samples: int = 5000,
    val_split: float = 0.1,
    test_split: float = 0.1,
    random_seed: int = 42,
) -> tuple:
    """Generate a balanced synthetic dataset and return train/valid/test splits.

    Parameters
    ----------
    n_samples : int
        Total number of samples to generate (will be evenly divided among 4 classes).
    val_split : float
        Fraction of the *training* data used for validation (remaining goes to test).
    test_split : float
        Fraction of the *training* data used for test (the rest is training).
    random_seed : int
        Seed for numpy RNG so results are reproducible.

    Returns
    -------
    ((x_train, y_train), (x_valid, y_valid), (x_test, y_test)) : tuple
        All labels are sparse integers (0‑3).
        Features are 128×128 spectrogram arrays with values in [0,1].
    """
    np.random.seed(random_seed)

    # Ensure total samples divisible by 4 for balance
    n_per_class = n_samples // 4
    remainder = n_samples % 4

    # Generate samples per class
    all_X = []
    all_y = []

    for lbl in range(4):
        # Add extra sample to first ``remainder`` classes
        count = n_per_class + (1 if lbl < remainder else 0)
        for _ in range(count):
            spec, label = _make_sample(lbl, additional_noise=(lbl == 3))
            all_X.append(spec)
            all_y.append(label)

    # Shuffle
    idx = np.random.permutation(len(all_X))
    all_X = np.array([all_X[i] for i in idx])
    all_y = np.array([all_y[i] for i in idx])

    # Compute splits
    n_total = len(all_X)
    n_test = int(n_total * test_split)
    n_val = int(n_total * val_split)
    n_train = n_total - n_test - n_val

    # Ensure at least one sample in each split
    n_test = max(1, n_test)
    n_val = max(1, n_val)
    n_train = max(1, n_train)

    x_train = all_X[:n_train]
    y_train = all_y[:n_train]

    x_valid = all_X[n_train:n_train + n_val]
    y_valid = all_y[n_train:n_train + n_val]

    x_test = all_X[n_train + n_val:]
    y_test = all_y[n_train + n_val:]

    # Ensure correct dtypes
    x_train = x_train.astype(np.float32)
    x_valid = x_valid.astype(np.float32)
    x_test = x_test.astype(np.float32)

    y_train = y_train.astype(np.int32)
    y_valid = y_valid.astype(np.int32)
    y_test = y_test.astype(np.int32)

    print(f"Dataset generated: {n_train} train, {n_val} valid, {n_test} test samples")
    return (x_train, y_train), (x_valid, y_valid), (x_test, y_test)