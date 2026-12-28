"""
Table vibration physics model.

Uses a simplified 1D wave equation model for the table length direction.
The table is modelled as a thin rectangular plate excited by a point force.
Vertical displacement is computed via modal superposition of the first few
normal modes, with exponential structural damping.

Typical parameters:
- MDF: young ~10 GPa, density ~700 kg/m3, poisson 0.3
- Wood: young ~12 GPa, density ~550 kg/m3, poisson 0.3
- Glass: young ~60 GPa, density ~2500 kg/m3, poisson 0.22
"""

import numpy as np


class TableVibration:
    """Model vertical vibration of a tabletop surface.

    Parameters
    ----------
    length : float
        Table length along x (m). Default 1.5.
    width : float
        Table width along y (m). Default 0.8.
    thickness : float
        Panel thickness (m). Default 0.02.
    young_modulus : float
        Young's modulus Pa. Default 10e9 (MDF).
    density : float
        Material density kg/m3. Default 700.
    poisson_ratio : float
        Poisson's ratio. Default 0.3.
    loss_factor : float
        Loss factor loss per radian (structural damping). Default 0.02.
    """

    def __init__(
        self,
        length: float = 1.5,
        width: float = 0.8,
        thickness: float = 0.02,
        young_modulus: float = 10e9,
        density: float = 700.0,
        poisson_ratio: float = 0.3,
        loss_factor: float = 0.02,
    ):
        self.length = length
        self.width = width
        self.thickness = thickness
        self.young = young_modulus
        self.density = density
        self.poisson = poisson_ratio
        self.loss_factor = loss_factor

    # ------------------------------------------------------------------
    # Internal helpers – natural frequencies of a simply-supported plate
    # ------------------------------------------------------------------
    def _natural_freq(self, m: int, n: int) -> float:
        """Analytical natural frequency (Hz) for mode (m,n) of a rectangular plate.

        Uses Kirchhoff-Love plate theory, simply supported edges.
        ω_mn = (π^2) * sqrt( (m^2/Lx^2 + n^2/Ly^2)^2 * D / (ρ h) )
        where D = bending stiffness = E h^3 / [12 (1-ν^2)].
        """
        h = self.thickness
        E = self.young
        ρ = self.density
        ν = self.poisson
        D = E * h ** 3 / (12 * (1 - ν ** 2))
        ω_mn = (np.pi ** 2) * np.sqrt(( (m / self.length) ** 2 + (n / self.width) ** 2 ) ** 2 * D / ρ)
        fn = ω_mn / (2 * np.pi)
        return fn

    # ------------------------------------------------------------------
    # Public: displacement due to a point harmonic force
    # ------------------------------------------------------------------
    def compute_displacement(
        self,
        force_location: tuple[float, float],  # (x, y) in metres from one corner
        force_magnitude: float,               # N (positive magnitude)
        time: float | np.ndarray,             # time(s) at which to evaluate
        mode_order: int = 3,                   # number of modes per direction (m,n up to mode_order)
    ) -> np.ndarray:
        """Compute vertical displacement (mm) at force_location over time.

        The force is assumed to act at force_location; the displacement is
        returned at the same location (participation factor included).

        Structural damping is applied via loss_factor (modal damping ratio ζ ≈ loss_factor/2).

        Parameters
        ----------
        force_location : tuple[float, float]
            (x, y) position on the table where the force is applied (and where we
            evaluate displacement). Metres from the (0,0) corner.
        force_magnitude : float
            Magnitude of the vertical point force in Newtons.
        time : float or np.ndarray
            Simulation time(s) in seconds.
        mode_order : int
            Number of half-wavelength modes to include per dimension (default 3).

        Returns
        -------
        np.ndarray
            Displacement in millimetres at the given time(s).
        """
        # Ensure time is an array
        t = np.atleast_1d(time).astype(float)

        x, y = force_location
        # Clamp to table boundaries
        x = np.clip(x, 0, self.length)
        y = np.clip(y, 0, self.width)

        # Bending stiffness
        h = self.thickness
        E = self.young
        ρ = self.density
        ν = self.poisson
        D = E * h ** 3 / (12 * (1 - ν ** 2))

        # Mass per unit area
        m_a = ρ * h

        # Displacement initialisation
        w = np.zeros_like(t, dtype=float)

        # Modal superposition (force at (x,y) participating in mode (m,n))
        # For a point force F0 * cos(ωt) the steady-state amplitude is used;
        # here we just use a transient impulse response approximation:
        # w += (F0 / (ρ h ω_mn^2)) * φ_mn(x,y) * exp(-ζ ω_mn t) * sin(ω_mn t)
        # We'll sum a few modes.

        for m in range(1, mode_order + 1):
            for n in range(1, mode_order + 1):
                # Natural frequency (Hz)
                ω_mn = 2 * np.pi * self._natural_freq(m, n)
                # Bending mode shape φ_mn(x,y) = sin(mπ x / L) * sin(nπ y / W)
                φ = np.sin(m * np.pi * x / self.length) * np.sin(n * np.pi * y / self.width)

                # Damping ratio ζ ≈ loss_factor/2
                ζ = self.loss_factor / 2.0

                # Modal participation factor for a point force F0
                # We'll use a simple static compliance: F0 / (ρ h ω_mn^2)
                # and multiply by mode shape.
                # Add exponential decay and sinusoidal oscillation (impulse response)
                ω_d = ω_mn * np.sqrt(1 - ζ ** 2)  # damped natural frequency
                # Assume an impulse at t=0; response = (F0/(ρ h ω_d)) * φ * exp(-ζ ω_mn t) * sin(ω_d t)
                # Scale force by a small factor to keep displacements in mm range
                amplitude = force_magnitude / (ρ * h * ω_mn **2) * 1e3  # convert to mm·N normalization

                decay = np.exp(-ζ * ω_mn * t)
                oscillation = np.sin(ω_d * t)

                w += amplitude * φ * decay * oscillation

        # Return in mm
        return w


# Quick test harness
if __name__ == "__main__":
    # Example: create a 1.5m x 0.8m MDF table 2cm thick
    tbl = TableVibration(length=1.5, width=0.8, thickness=0.02, young_modulus=10e9, density=700, loss_factor=0.02)

    # Force at centre (0.75, 0.4) N magnitude 0.5 N, evaluate at 0.01s steps
    t = np.linspace(0, 0.5, 200)
    disp = tbl.compute_displacement(force_location=(0.75, 0.4), force_magnitude=0.5, time=t)
    print(f"Max displacement (mm): {np.max(np.abs(disp)):.3f}")