"""
MEMS Microphone + ADC model.

Models:
- Pressure to voltage conversion (sensitivity 20 mV/Pa typical)
- Quantisation noise (uniform)
- Internal circuit gaussian noise
- int16 clip
- Configurable background noise types (white, fan, traffic)
"""

import numpy as np


class MEMSMicrophone:
    """Simulate a MEMS microphone with ADC.

    Parameters
    ----------
    sample_rate : int, default 16000
        Sampling frequency in Hz.
    bit_depth : int, default 16
        ADC resolution in bits.
    noise_floor_dbfs : float, default -85
        Signal-to-noise ratio floor in dBFS (referenced to full scale).
    sensitivity_mv_pa : float, default 20e-3
        Microphone sensitivity mV/Pa.
    background_noise : {"white", "fan", "traffic"}, default "white"
        Type of background noise added to the signal.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        bit_depth: int = 16,
        noise_floor_dbfs: float = -85.0,
        sensitivity_mv_pa: float = 20e-3,
        background_noise: str = "white",
    ):
        self.sample_rate = sample_rate
        self.bit_depth = bit_depth
        self.noise_floor_dbfs = noise_floor_dbfs
        self.sensitivity = sensitivity_mv_pa
        self.background_noise = background_noise

        # Quantisation step for int16
        self.q_step = 2 ** (bit_depth - 1)  # full-scale peak

    def _add_quantisation_noise(self, signal: np.ndarray) -> np.ndarray:
        """Add uniform quantisation noise (modelled as adding LSB)."""
        # Uniform noise in [-q_step/2, q_step/2]
        unif = np.random.uniform(-self.q_step / 2, self.q_step / 2, size=signal.shape)
        return signal + unif

    def _add_gaussian_noise(self, signal: np.ndarray, rms: float) -> np.ndarray:
        """Add gaussian noise with given RMS voltage."""
        gauss = np.random.normal(0, rms, size=signal.shape)
        return signal + gauss

    def _background_noise(self, duration: float) -> np.ndarray:
        """Generate background noise segment of given duration."""
        n_samples = int(duration * self.sample_rate)
        if self.background_noise == "white":
            # White noise scaled to achieve approx noise floor
            noise = np.random.randn(n_samples)
            # Normalise to 0 dBFS then adjust
            if np.max(np.abs(noise)) > 0:
                noise = noise / np.max(np.abs(noise))
            # Target noise floor relative to full-scale int16 (32767)
            # dBFS = 20 * log10(rms / 1.0) where full scale rms = 1/√2 ≈ 0.707
            # We'll simply scale later per desired floor.
            noise = noise * 32767 / 10 ** (self.noise_floor_dbfs / 20)
        elif self.background_noise == "fan":
            # Simulated fan noise: low-frequency dominant
            t = np.arange(n_samples) / self.sample_rate
            noise = np.sin(2 * np.pi * 150 * t) * np.random.randn(n_samples) * 0.5
            noise = noise * 32767 / 10 ** (self.noise_floor_dbfs / 20)
        elif self.background_noise == "traffic":
            # Broadband with some peaks
            t = np.arange(n_samples) / self.sample_rate
            noise = np.random.randn(n_samples) * 0.3 + np.sin(2 * np.pi * 200 * t) * 0.2
            noise = noise * 32767 / 10 ** (self.noise_floor_dbfs / 20)
        else:
            noise = np.random.randn(n_samples)
        return noise.astype(np.int16)

    def read(self, signal_clean: np.ndarray, duration: float | None = None) -> np.ndarray:
        """Simulate microphone acquisition.

        Parameters
        ----------
        signal_clean : np.ndarray
            Clean pressure-derived voltage signal (float, same length as sample_rate*duration).
        duration : float, optional
            Duration in seconds; if None uses len(signal_clean)/sample_rate.

        Returns
        -------
        np.ndarray
            int16 recorded signal including quantisation, gaussian and background noise.
        """
        if duration is None:
            duration = len(signal_clean) / self.sample_rate

        # Convert pressure (Pa) to voltage (V) using sensitivity
        # sensitivity_mv_pa -> mV/Pa, so V/Pa = sensitivity_mv_pa * 1e-3
        voltage = signal_clean * self.sensitivity * 1e-3

        # Add internal gaussian noise referred to input.
        # Determine rms from noise floor: noise_floor_dbfs refers to full-scale rms.
        # Full-scale rms for int16 = 32767 / sqrt(2) ≈ 23170
        fs_rms = 32767.0 / np.sqrt(2)
        noise_rms = fs_rms * 10 ** (self.noise_floor_dbfs / 20)
        voltage = self._add_gaussian_noise(voltage, noise_rms)

        # Add quantisation noise
        voltage = self._add_quantisation_noise(voltage)

        # Convert to int16 (clip to [-32768, 32767])
        int16_signal = np.clip(voltage, -32768, 32767).astype(np.int16)

        # Add background noise in digital domain (after quantisation) for realism
        bg = self._background_noise(duration)
        # Mix background at appropriate level; ensure same length
        n = len(int16_signal)
        bg = bg[:n]
        # Level mix: background already scaled to noise floor; we blend 0-100%
        mix_factor = 0.5  # equal mix for demo
        mixed = int16_signal * (1 - mix_factor) + bg * mix_factor
        mixed = np.clip(mixed, -32768, 32767).astype(np.int16)

        return mixed