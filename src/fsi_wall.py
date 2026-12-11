"""Motion of the slit walls, sampled at the time steps of the flow solver."""

from dataclasses import dataclass

import numpy as np

from aperture_model import ApertureConfig, driving_pressure, opening


@dataclass
class WallMotion:
    """Prescribed motion of the two walls, which stay symmetric about the jet axis.

    Attributes:
        opening_m: Distance between the walls at each step.
        pressure_pa: Pressure of the reservoir at each step.
    """

    opening_m: np.ndarray
    pressure_pa: np.ndarray

    @classmethod
    def from_aperture(cls, config: ApertureConfig, dt: float, steps: int) -> "WallMotion":
        """Sample the motion that was chosen by ear with the quasi-steady model."""
        t = np.arange(steps) * dt
        return cls(opening(config, t), driving_pressure(config, t))
