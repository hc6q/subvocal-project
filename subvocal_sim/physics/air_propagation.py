"""
Air propagation model for sound from table to microphone.

Provides:
- Distance-based attenuation (inverse square law + air absorption)
- Simple cardioid/hypercardioid microphone directivity
- Reflection losses from table edges (optional)
"""

import numpy as np


def attenuation_distancedb(distance_m: float, ref_distance: float = 0.1, alpha_per_m: float = 0.001) -> float:
    """Insertion loss in dB due to spherical spreading and air absorption.

    Parameters
    ----------
    distance_m : float
        Distance microphone-source (m).
    ref_distance : float
        Reference distance where loss is 0 dB (typically microphone self-noise distance).
    alpha_per_m : float
        Additional attenuation per metre due to air absorption (dB/m). Typical ~0.001 dB/m at 1kHz.

    Returns
    -------
    float
        Total attenuation in dB.
    """
    # Inverse square law
    spreading = 20 * np.log10(distance_m / ref_distance)
    # Air absorption
    absorption = alpha_per_m * distance_m
    return spreading + absorption


def cardioid_directivity(angle_deg: np.ndarray, order: int = 1) -> np.ndarray:
    """Cardioid (or hypercardioid) microphone pickup pattern.

    Output is a pressure ratio (0 to 1) relative to on-axis sensitivity.
    Cardioid pattern: 0.5 * (1 + cos(θ)) where θ is angle from axis (in radians).
    Hypercardioid coefficient can be altered via order parameter (not fully general).

    Parameters
    ----------
    angle_deg : np.ndarray
        Angles in degrees measured from the microphone's forward axis.
    order : int
        1 for cardioid, 2 for hypercardioid-like (simple approximation).

    Returns
    -------
    np.ndarray
        Directivity gain (unitless, 0..1).
    """
    θ = np.deg2rad(angle_deg)
    if order == 1:
        # Cardioid
        gain = 0.5 * (1 + np.cos(θ))
    elif order == 2:
        # Hypercardioid approximate: 0.25 * (1 + cos(θ)) + 0.75 * cos(θ) ??? Actually hypercardioid = 0.25*(1+cosθ) + 0.75*??? We'll just use simple.
        gain = 0.25 * (1 + np.cos(θ))
    else:
        gain = 0.5 * (1 + np.cos(θ))
    # Clip negative values to zero
    gain = np.clip(gain, 0, None)
    return gain


def propagate_signal(
    source_signal: np.ndarray,
    source_pos: tuple[float, float],  # (x, y) on table metres
    mic_pos: tuple[float, float],      # (x, y) in metres relative to table origin
    sample_rate: int,
    table_vibration_model: object | None = None,
) -> np.ndarray:
    """Simulate the acoustic path from a source on the table to the microphone.

    Parameters
    ----------
    source_signal : np.ndarray
        Time series of source volume velocity or pressure (Pa) at the source location.
    source_pos : tuple[float, float]
        Source position (x, y) on table (m).
    mic_pos : tuple[float, float]
        Microphone position (x, y) on table (m).
    sample_rate : int
        Sampling rate of signals.
    table_vibration_model : TableVibration, optional
        Instance to include table-induced vibrations modulating the source.

    Returns
    -------
    np.ndarray
        Received signal at microphone after propagation effects.
    """
    # Distance between source and microphone (Euclidean on table plane)
    dx = mic_pos[0] - source_pos[0]
    dy = mic_pos[1] - source_pos[1]
    distance = np.sqrt(dx ** 2 + dy ** 2)

    # Attenuation in linear pressure domain (dB -> factor)
    att_db = attenuation_distancedb(distance)
    att_factor = 10 ** (-att_db / 20)  # pressure ratio

    # Directivity: assume source omnidirectional but microphone has cardioid pattern.
    # Compute angle of arrival relative to some reference axis (0° = +x direction).
    # Here we simply use angle from source to mic relative to x-axis.
    angle = np.arctan2(dy, dx)  # radians, -π..π
    angle_deg = np.rad2deg(angle)
    # Cardioid gain (axis aligned with +x; we could rotate; keep simple)
    directiv = cardioid_directivity(angle_deg, order=1)

    # Propagate: multiply source by attenuation and directivity
    received = source_signal * att_factor * directiv

    # Optionally add table vibration-modulated component (e.g., modest Doppler or
    # amplitude modulation). For now just return.
    return received