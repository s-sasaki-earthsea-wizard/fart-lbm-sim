"""Convert signals sampled at every lattice step into audio.

The lattice rate is several MHz, so the signals are low-pass filtered before
they are resampled; otherwise ultrasound would fold into the audible band.
"""

from dataclasses import dataclass

import numpy as np
from scipy import signal
from scipy.interpolate import CubicSpline
from scipy.io import wavfile


@dataclass
class AudioConfig:
    """Parameters of the audio output.

    Attributes:
        sample_rate: Rate of the WAV files in Hz.
        lowpass_hz: Upper edge of the pass band.
        highpass_hz: Removes the mean and slow drift below this frequency.
        skip_ms: Start-up time to drop, in which the jet first crosses the domain.
        fade_ms: Length of the fades that avoid clicks at both ends.
        peak: Peak of the normalized WAV relative to full scale.
    """

    sample_rate: int = 48000
    lowpass_hz: float = 20000.0
    highpass_hz: float = 20.0
    skip_ms: float = 10.0
    fade_ms: float = 5.0
    peak: float = 0.9


def flow_derivative(flow: np.ndarray, dt: float) -> np.ndarray:
    """Return dQ/dt, proportional to the far-field sound of a small outlet."""
    return np.gradient(flow, dt)


def resample(x: np.ndarray, dt: float, config: AudioConfig) -> np.ndarray:
    """Low-pass filter a lattice-rate signal and resample it to the audio rate."""
    nyquist = config.sample_rate / 2.0
    if not config.lowpass_hz < nyquist:
        raise ValueError("lowpass_hz must be below half the sample rate")
    # Thin out first, to at least 8 times the audio rate, to keep the next filter short.
    factor = max(1, int(1.0 / dt / (8.0 * config.sample_rate)))
    coarse = signal.decimate(x, factor, ftype="fir") if factor > 1 else x
    rate = 1.0 / (dt * factor)
    taps, beta = signal.kaiserord(80.0, (nyquist - config.lowpass_hz) / (rate / 2.0))
    taps |= 1  # an odd length keeps the delay a whole number of samples
    cutoff = 0.5 * (nyquist + config.lowpass_hz)
    fir = signal.firwin(taps, cutoff, window=("kaiser", beta), fs=rate)
    smooth = signal.fftconvolve(coarse, fir, mode="same")
    duration = (len(coarse) - 1) / rate
    times = np.arange(int(duration * config.sample_rate) + 1) / config.sample_rate
    return CubicSpline(np.arange(len(coarse)) / rate, smooth)(times)


def condition(x: np.ndarray, config: AudioConfig) -> np.ndarray:
    """Drop the start-up, remove the drift and fade both ends; units are kept."""
    x = x[round(config.skip_ms * 1e-3 * config.sample_rate) :]
    fade = round(config.fade_ms * 1e-3 * config.sample_rate)
    if len(x) < max(2 * fade, 16):
        raise ValueError("the signal is too short for skip_ms and fade_ms")
    sos = signal.butter(2, config.highpass_hz, "highpass", fs=config.sample_rate, output="sos")
    x = signal.sosfiltfilt(sos, x - x.mean())
    if fade > 0:
        ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(fade) / fade)
        x[:fade] *= ramp
        x[-fade:] *= ramp[::-1]
    return x


def write_wav(path, x: np.ndarray, config: AudioConfig) -> float:
    """Write a normalized 16-bit WAV file.

    Returns:
        The physical value that corresponds to full scale. Every file is
        normalized on its own, so loudness is not comparable between files.
    """
    peak = float(np.abs(x).max())
    if not np.isfinite(peak) or peak == 0.0:
        raise ValueError("the signal is silent or not finite")
    full_scale = peak / config.peak
    wavfile.write(path, config.sample_rate, np.round(x / full_scale * 32767).astype(np.int16))
    return full_scale
