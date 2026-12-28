"""
Table Accelerometer model.

Captures vibrations transmitted through the table structure.
The output is proportional to the normal displacement of the surface.
"""

import numpy as np


class TableAccelerometer:
    """Simulate a tri-axial accelerometer mounted on the table surface.

    Parameters
    ----------
    sample_rate : int, default 16000
        Sampling frequency in Hz.
    sensitivity_mg_per_ms2 : float, default 1000
        Sensitivity: mg per ms^-2 (typical 1000 mg/g).
    noise_floor_ms2 : float, default 1e-4
        RMS noise floor of the sensor in m/s^2.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        sensitivity_mg_per_ms2: float = 1000.0,
        noise_floor_ms2: float = 1e-4,
    ):
        self.sample_rate = sample_rate
        self.sensitivity = sensitivity_mg_per_ms2  # mg per ms/s2
        self.noise_floor_ms2 = noise_floor_ms2

    def read(self, displacement_mm: float | np.ndarray, duration: float | None = None) -> np.ndarray:
        """Convert vertical displacement (mm) to accelerometer counts.

        Parameters
        ----------
        displacement_mm : float or np.ndarray
            Vertical displacement in mm (can be scalar or array over time).
        duration : float, optional
            If displacement is scalar, time series length = duration * sample_rate.

        Returns
        -------
        np.ndarray
            Simulated accelerometer counts (int16) proportional to displacement
            plus Gaussian noise.
        """
        is_scalar = np.isscalar(displacement_mm) or (isinstance(displacement_mm, np.ndarray) and displacement_mm.ndim == 0)

        if is_scalar:
            if duration is None:
                duration = 1.0  # default 1 s
            n = int(self.sample_rate * duration)
            # Displacement constant over the window -> acceleration ~ 0 Hz, but we model
            # a simple conversion: a = (2πf)^2 * x; here we just map displacement to
            # an equivalent velocity change and then acceleration noise.
            # For simplicity, treat as a pseudo-acquisition: output proportional to displacement.
            base = displacement_mm * self.sensitivity  # mg
            # Add gaussian noise
            noise_mg = np.random.normal(0, self.noise_floor_ms2 * 1000, size=n)  # mg
            counts = base + noise_mg
            # Scale to int16 range (-32768..32767) assuming full-scale ~ 2g = 2000 mg
            full_scale = 2000.0
            counts_int16 = np.int16(counts / full_scale * 32767)
        else:
            # array case
            n = len(displacement_mm)
            base = displacement_mm * self.sensitivity
            noise_mg = np.random.normal(0, self.noise_floor_ms2 * 1000, size=n)
            counts = base + noise_mg
            full_scale = 2000.0
            counts_int16 = np.int16((counts / full_scale) * 32767)

        return counts_int16