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
        hiss: RMS of jet noise to add, relative to the sound. It replaces the sound
            above ``treble_hz``, where moving walls leave numerical noise. 0 keeps
            the sound as computed.
        treble_hz: Lower edge of the added noise.
    """

    sample_rate: int = 48000
    lowpass_hz: float = 20000.0
    highpass_hz: float = 20.0
    skip_ms: float = 10.0
    fade_ms: float = 5.0
    peak: float = 0.9
    hiss: float = 0.0
    treble_hz: float = 5000.0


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


def condition(x: np.ndarray, config: AudioConfig, flow: np.ndarray | None = None) -> np.ndarray:
    """Drop the start-up, remove the drift and fade both ends; units are kept.

    Args:
        x: Signal at the audio rate.
        config: Parameters of the audio.
        flow: Flow at the same samples, for the hiss that replaces the treble; None
            keeps the treble.
    """
    skip = round(config.skip_ms * 1e-3 * config.sample_rate)
    x = x[skip:]
    fade = round(config.fade_ms * 1e-3 * config.sample_rate)
    if len(x) < max(2 * fade, 16):
        raise ValueError("the signal is too short for skip_ms and fade_ms")
    sos = signal.butter(2, config.highpass_hz, "highpass", fs=config.sample_rate, output="sos")
    x = signal.sosfiltfilt(sos, x - x.mean())
    if flow is not None:
        # After the filter, as the level of the hiss follows that of the sound.
        x = replace_treble(x, flow[skip:], config)
    if fade > 0:
        ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(fade) / fade)
        x[:fade] *= ramp
        x[-fade:] *= ramp[::-1]
    return x


def replace_treble(x: np.ndarray, flow: np.ndarray, config: AudioConfig) -> np.ndarray:
    """Replace the treble by noise that follows the flow, as the noise of a jet does.

    This is sound design, not a result of the flow solver.

    Args:
        x: Sound at the audio rate.
        flow: Flow at the same samples.
        config: Parameters of the audio.
    """
    if config.hiss == 0.0:
        return x
    sos = signal.butter(4, config.treble_hz, "highpass", fs=config.sample_rate, output="sos")
    noise = np.random.default_rng(0).standard_normal(len(x)) * np.maximum(flow, 0.0)
    noise = signal.sosfiltfilt(sos, noise)
    base, level = x - signal.sosfiltfilt(sos, x), noise.std()
    return base + noise * config.hiss * x.std() / level if level > 0.0 else base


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
