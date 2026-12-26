"""Features that tell a pulsed sound from steady noise.

The reference values of real recordings are in the wiki page
"Flatus-Sound-Mechanism"; they were measured with the same definitions.
"""

import numpy as np
from scipy import signal


def pulse_modulation(x: np.ndarray, rate: int) -> float:
    """Return the variation of the envelope above 500 Hz, relative to its mean."""
    sos = signal.butter(4, 500, "highpass", fs=rate, output="sos")
    window = np.hanning(int(0.003 * rate))
    power = np.convolve(signal.sosfiltfilt(sos, x) ** 2, window / window.sum(), "same")
    envelope = np.sqrt(np.maximum(power, 0.0))
    return float(envelope.std() / envelope.mean())


def periodicity(x: np.ndarray, rate: int) -> tuple[float, float]:
    """Return the median autocorrelation peak and the pitch in Hz.

    The pitch is NaN if no 100 ms window has a peak above 0.6.
    """
    n, hop = int(0.1 * rate), int(0.02 * rate)
    window = np.hanning(n)

    def autocorrelation(frame):
        r = np.fft.irfft(np.abs(np.fft.rfft(frame, 4 * n)) ** 2)[:n]
        return r / (r[0] + 1e-20)

    taper = autocorrelation(window) + 1e-6
    low, high = int(rate / 700), int(min(rate / 25, 0.6 * n))
    results = []
    for start in range(0, len(x) - n + 1, hop):
        frame = x[start : start + n]
        r = autocorrelation((frame - frame.mean()) * window) / taper
        below = np.nonzero(r < 0.2)[0]  # skip the shoulder of the zero-lag peak
        begin = max(low, below[0] if len(below) else n)
        peaks, _ = signal.find_peaks(r[begin:high])
        strength, pitch = 0.0, np.nan
        if len(peaks):
            values = r[begin + peaks]
            if values.max() > 0.0:
                k = int(np.argmax(values > 0.88 * values.max()))
                strength, pitch = min(values[k], 0.999), rate / (begin + peaks[k])
        results.append((frame.std(), strength, pitch))
    if not results:
        return float("nan"), float("nan")
    level, strength, pitch = np.array(results).T
    loud = level > 0.15 * level.max()
    pitched = loud & (strength > 0.6)
    f0 = float(np.median(pitch[pitched])) if pitched.any() else float("nan")
    return float(np.median(strength[loud])), f0


def spectral_centroid(x: np.ndarray, rate: int) -> float:
    """Return the power-weighted mean frequency in Hz."""
    power = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    return float((np.fft.rfftfreq(len(x), 1 / rate) * power).sum() / (power.sum() + 1e-30))


def measure(x: np.ndarray, rate: int) -> dict:
    """Return all features of one event."""
    strength, f0 = periodicity(x, rate)
    return {
        "pulse_modulation": pulse_modulation(x, rate),
        "periodicity": strength,
        "pitch_hz": f0,
        "crest_factor": float(np.abs(x).max() / x.std()),
    }
