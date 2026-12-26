"""Sound of a slit whose opening follows a prescribed motion, without a flow solver.

At every instant the flow is taken to be the steady flow through the current
opening, driven by the pressure across it::

    dp = (1 + K) rho U^2 / 2 + 12 mu L U / h^2

The inertia of the air in the slit and the turbulence of the jet are neglected.
Zhang et al. (2002, doi:10.1121/1.1506159) found this to predict the sound of a driven
orifice in a tube well at 70-120 Hz, but dropped the parts above about 600 Hz.
The wall motion is an input, so this tells which motions sound right, not
which motions occur.
"""

import math
from dataclasses import dataclass

import numpy as np

AIR_DENSITY = 1.2  # kg/m^3
AIR_VISCOSITY = 1.5e-5  # m^2/s
ENTRY_LOSS = 0.5  # assumed, as in ADR-0001
OVERSAMPLING = 16  # relative to the audio rate, to keep the closing edge sharp


@dataclass
class ApertureConfig:
    """Motion of the slit and the flow conditions.

    Attributes:
        duration_ms: Length of the event.
        frequency_hz: Opening cycles per second at the start.
        glide_semitones: Pitch change from the start to the end.
        open_quotient: Fraction of a cycle in which the slit is open.
        peak_position: Time of the widest opening as a fraction of the open time;
            above 0.5 the slit closes faster than it opens.
        contact_softness: 1 stops the walls abruptly when they meet; 2 stops them gently.
        max_opening_mm: Widest opening.
        min_opening_mm: Narrowest opening; 0 closes the slit completely.
        period_jitter: Standard deviation of the cycle length, relative.
        opening_jitter: Standard deviation of the widest opening, relative.
        rate_wander_semitones: Standard deviation of a slow random change of the rate.
        rate_wander_ms: Time over which the slow change is correlated.
        missed_share: Share of the cycles in which the slit stays closed.
        pressure_pa: Pressure across the slit.
        attack_ms: Rise time of the pressure.
        release_ms: Fall time of the pressure.
        slit_length_mm: Length of the slit along the flow.
        depth_mm: Width of the slit across the flow (assumed, not measured).
        viscosity_ratio: Viscosity relative to air.
        hiss: RMS of the added noise that follows the flow, relative to the pulses,
            in the audio band.
        seed: Seed of the random numbers.
    """

    duration_ms: float = 800.0
    frequency_hz: float = 150.0
    glide_semitones: float = 0.0
    open_quotient: float = 0.6
    peak_position: float = 0.7
    contact_softness: float = 1.0
    max_opening_mm: float = 2.0
    min_opening_mm: float = 0.0
    period_jitter: float = 0.03
    opening_jitter: float = 0.03
    rate_wander_semitones: float = 0.0
    rate_wander_ms: float = 100.0
    missed_share: float = 0.0
    pressure_pa: float = 2800.0
    attack_ms: float = 15.0
    release_ms: float = 60.0
    slit_length_mm: float = 10.0
    depth_mm: float = 10.0
    viscosity_ratio: float = 1.0
    hiss: float = 0.0
    seed: int = 0

    def __post_init__(self):
        if not 0.0 < self.open_quotient <= 1.0 or not 0.0 < self.peak_position < 1.0:
            raise ValueError("open_quotient and peak_position must be fractions")
        if not 0.0 <= self.min_opening_mm < self.max_opening_mm:
            raise ValueError("min_opening_mm must be below max_opening_mm")


def _wander(config: ApertureConfig) -> tuple[np.ndarray, np.ndarray]:
    """Return times in s and the slow random change of the rate in semitones."""
    step = config.rate_wander_ms * 1e-3 / 10.0
    n = int(config.duration_ms * 1e-3 / step) + 2
    kernel = np.exp(-0.5 * (np.arange(-30, 31) / 10.0) ** 2)
    noise = np.random.default_rng([config.seed, 2]).standard_normal(n + len(kernel) - 1)
    smooth = np.convolve(noise, kernel / np.sqrt((kernel**2).sum()), "valid")
    return np.arange(n) * step, config.rate_wander_semitones * smooth


def cycle_series(config: ApertureConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the start and the length in s and the relative widest opening of every cycle."""
    # The slow change and the missed cycles have random numbers of their own, so
    # that the other cycles stay the same when they are switched on.
    rng, missed = np.random.default_rng(config.seed), np.random.default_rng([config.seed, 3])
    duration = config.duration_ms * 1e-3
    times, wander = _wander(config)
    starts, periods, peaks = [], [], []
    start = 0.0
    while start < duration:
        pitch = config.frequency_hz * 2.0 ** (config.glide_semitones / 12.0 * start / duration)
        if config.rate_wander_semitones:
            pitch *= 2.0 ** (np.interp(start, times, wander) / 12.0)
        jitter, size = np.clip(rng.standard_normal(2), -2.5, 2.5)
        starts.append(start)
        periods.append(max(0.2, 1.0 + config.period_jitter * jitter) / pitch)
        peaks.append(max(0.0, 1.0 + config.opening_jitter * size))
        if missed.uniform() < config.missed_share:
            peaks[-1] = 0.0
        start += periods[-1]
    return np.array(starts), np.array(periods), np.array(peaks)


def opening(config: ApertureConfig, t: np.ndarray, series: tuple | None = None) -> np.ndarray:
    """Return the opening h(t) in m.

    Args:
        config: Shape of the motion within a cycle.
        t: Times in s.
        series: Start, length and relative widest opening of every cycle; by
            default those of ``cycle_series(config)``.
    """
    h = np.zeros_like(t)
    for start, period, peak in zip(*(series or cycle_series(config))):
        first, last = np.searchsorted(t, [start, start + config.open_quotient * period])
        x = (t[first:last] - start) / (config.open_quotient * period)
        rise = np.sin(0.5 * np.pi * np.minimum(x / config.peak_position, 1.0))
        fall = np.cos(
            0.5 * np.pi * np.maximum(x - config.peak_position, 0.0) / (1.0 - config.peak_position)
        )
        h[first:last] = peak * np.minimum(rise, fall).clip(0.0) ** config.contact_softness
    span = config.max_opening_mm - config.min_opening_mm
    return (config.min_opening_mm + span * h) * 1e-3


def driving_pressure(config: ApertureConfig, t: np.ndarray) -> np.ndarray:
    """Return the pressure across the slit in Pa, with smooth ends."""
    end = config.duration_ms * 1e-3
    up, down = np.ones_like(t), np.ones_like(t)
    if config.attack_ms > 0.0:
        up = np.clip(t / (config.attack_ms * 1e-3), 0.0, 1.0)
    if config.release_ms > 0.0:
        down = np.clip((end - t) / (config.release_ms * 1e-3), 0.0, 1.0)
    return config.pressure_pa * (0.5 - 0.5 * np.cos(np.pi * np.minimum(up, down)))


def steady_flow(config: ApertureConfig, h: np.ndarray, pressure: np.ndarray) -> np.ndarray:
    """Return the volume flow in m^3/s for each opening and pressure."""
    h = np.maximum(h, 1e-7)
    a = 0.5 * AIR_DENSITY * (1.0 + ENTRY_LOSS)
    viscosity = config.viscosity_ratio * AIR_VISCOSITY
    b = 12.0 * AIR_DENSITY * viscosity * config.slit_length_mm * 1e-3 / h**2
    speed = 2.0 * pressure / (b + np.sqrt(b * b + 4.0 * a * pressure) + 1e-30)
    return speed * h * config.depth_mm * 1e-3


def simulate(
    config: ApertureConfig, sample_rate: int, series: tuple | None = None
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute the flow out of the moving slit.

    Args:
        config: Motion of the slit and the flow conditions.
        sample_rate: Audio rate; the result is sampled ``OVERSAMPLING`` times faster.
        series: The cycles, if they are not those of the config; see ``opening``.

    Returns:
        The time step, the opening in m and the volume flow in m^3/s.
    """
    dt = 1.0 / (sample_rate * OVERSAMPLING)
    t = np.arange(round(config.duration_ms * 1e-3 / dt)) * dt
    h = opening(config, t, series)
    return dt, h, steady_flow(config, h, driving_pressure(config, t))


def add_hiss(x: np.ndarray, flow: np.ndarray, config: ApertureConfig) -> np.ndarray:
    """Add noise that follows the flow, at a level relative to the audio ``x``.

    The noise is made at the audio rate: white noise at the rate of ``flow``
    would lose most of its power when it is resampled.
    """
    if config.hiss == 0.0:
        return x
    noise = np.random.default_rng(config.seed + 1).standard_normal(len(x))
    noise *= np.interp(np.arange(len(x)) * OVERSAMPLING, np.arange(len(flow)), flow)
    level = noise.std()
    return x + noise * config.hiss * x.std() / level if level > 0.0 else x


def sound_level_db(derivative: np.ndarray, distance_m: float = 1.0) -> float:
    """Estimate the level of a point source in free air from dQ/dt in m^3/s^2."""
    pressure = AIR_DENSITY / (4.0 * math.pi * distance_m) * derivative
    return 20.0 * math.log10(pressure.std() / 20e-6)
