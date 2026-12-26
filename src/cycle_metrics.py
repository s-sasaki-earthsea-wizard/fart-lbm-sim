"""Cycle-by-cycle features of a pulsed sound: rate, glide, jitter, shimmer and jumps.

The frame-wise pitch of ``audio_metrics`` needs a regular sound; it fails on the
irregular pulse trains that sound most like a fart. Here every cycle is located
by matching the waveform around one pulse with the waveform that follows, so
that the periods are known one by one, however much they vary.

``scripts/check_features.py`` verifies the features with sounds of known jitter.
"""

import numpy as np
from scipy import signal

BAND_HZ = (30.0, 3000.0)  # the waveform is matched in this band
RATE_HZ = (25.0, 700.0)  # cycle rates that are searched
SEARCH = (0.45, 1.8)  # the next pulse is searched at these multiples of the usual period
HALF_WIDTH = 0.35  # of the usual period: half the length of the matched waveform
FIRST_PEAK = 0.85  # the first match this close to the best one is taken
MIN_MATCH = 0.5  # weaker matches are not counted as cycles
MIN_CYCLES = 8
MIN_SHARE = 0.6  # of the steps that must match, for the sound to count as pulsed
# The usual match of a sound that counts as pulsed. On sounds of known jitter the
# result is right for 79-97 % of the sounds above 0.9 and for 5-40 % below; a
# room or noise then adds 0.03 to 0.2 to the jitter (scripts/check_features.py).
USUAL_MATCH = 0.9
BURST_HZ = 20.0  # slower changes of the loudness are not bursts
BURST_DEPTH = 0.28  # least variation of the loudness, relative to its mean, to look for bursts
BURST_SCALES = (1, 2, 4, 8)  # the loudness is averaged over these multiples of the period
BURST_PROMINENCE = 0.3  # least drop between two bursts, relative to the usual height
BURST_SPREAD = 0.35  # largest spread of the distances of the bursts, relative to the median
BURST_FROM = 1.5  # bursts are at least this multiple of the period of the waveform apart
EARLIER = 0.65  # a match this much earlier than the best one is another pulse
JUMP = 0.5  # a change of the period by more than this multiple of the local period is a jump
LOCAL_CYCLES = 5  # the local period is taken over this many cycles on either side
WINDOW_CYCLES = 9  # length of the moving median from which the range of the rate is taken


def _first_peak(r: np.ndarray, low: int, high: int) -> tuple[float, float]:
    """Return the lag and the height of the first peak of ``r`` that is close to the best."""
    below = np.nonzero(r[:high] < 0.2 * r[0])[0]  # skip the shoulder of the zero-lag peak
    begin = max(low, below[0] if len(below) else low)
    peaks, _ = signal.find_peaks(r[begin:high])
    if not len(peaks):
        return float("nan"), 0.0
    values = r[begin + peaks]
    k = int(np.argmax(values > FIRST_PEAK * values.max()))
    return float(begin + peaks[k]), float(values[k] / (r[0] + 1e-20))


def _autocorrelation(y: np.ndarray) -> np.ndarray:
    return np.fft.irfft(np.abs(np.fft.rfft(y, 2 * len(y))) ** 2)[: len(y)]


def _loudness(y: np.ndarray, width: int) -> np.ndarray:
    """Return the mean of |y| over a triangular window of twice ``width`` samples."""
    box = np.ones(max(1, width)) / max(1, width)
    return np.convolve(np.convolve(np.abs(y), box, "same"), box, "same")


def _burst_period(y: np.ndarray, period: float, high: int) -> float:
    """Return the usual distance of the bursts of loudness, or NaN if they are irregular."""
    for scale in BURST_SCALES:
        width = int(round(scale * period))
        if 2 * width >= high:
            break
        loudness = _loudness(y, width)
        peaks, _ = signal.find_peaks(loudness)
        if not len(peaks):
            continue
        prominence = signal.peak_prominences(loudness, peaks)[0]
        heights = loudness[peaks]
        # Measured against the usual height of a burst, so that the ripple of
        # the noise between two bursts does not count as a burst.
        usual_height = np.median(heights[heights >= 0.25 * heights.max()])
        distances = np.diff(peaks[prominence >= BURST_PROMINENCE * usual_height])
        if len(distances) < 4:
            continue
        usual = float(np.median(distances))
        spread = 1.4826 * np.median(np.abs(distances - usual))  # robust standard deviation
        if spread <= BURST_SPREAD * usual and BURST_FROM * period <= usual < high:
            return usual
    return float("nan")


def _coarse_period(y: np.ndarray, rate: int) -> float:
    """Return a first guess of the usual period in samples, or NaN if there is none.

    The waveform repeats at the rate of the pulses, but also at the frequency
    at which each pulse rings (a room, a pipe). So the period of the waveform
    is taken first. If the loudness, averaged over that period, still comes in
    bursts, the bursts are the pulses and the shorter period was their ringing.
    Bursts without a regular distance leave the question open: NaN.
    """
    low, high = int(rate / RATE_HZ[1]), min(int(rate / RATE_HZ[0]), len(y) - 1)
    period, _ = _first_peak(_autocorrelation(y), low, high)
    slow = signal.butter(2, BURST_HZ, "highpass", fs=rate, output="sos")
    for _ in range(3):
        if not np.isfinite(period):
            break
        loudness = _loudness(y, int(round(period)))
        if signal.sosfiltfilt(slow, loudness).std() < BURST_DEPTH * loudness.mean():
            break
        period = _burst_period(y, period, high)
    return period


def _step(y: np.ndarray, energy: np.ndarray, mark: int, period: float, sign: int):
    """Find the pulse after (sign = 1) or before (sign = -1) the one at ``mark``.

    Returns:
        The distance to it in samples (with a fraction) and the correlation of the
        two waveforms, or None if the search would leave the signal.
    """
    half = max(2, int(HALF_WIDTH * period))
    lag_min, lag_max = int(SEARCH[0] * period), int(np.ceil(SEARCH[1] * period))
    if sign < 0:
        y, energy, mark = y[::-1], energy[::-1], len(y) - 1 - mark
    if mark - half < 0 or mark + half + lag_min + 3 >= len(y):
        return None
    lag_max = min(lag_max, len(y) - 1 - mark - half)
    template = y[mark - half : mark + half + 1]
    segment = y[mark - half + lag_min : mark + half + lag_max + 1]
    # energy[k] is the sum of squares of the 2 half + 1 samples centred on k
    norm = np.sqrt(energy[mark] * energy[mark + lag_min : mark + lag_max + 1]) + 1e-20
    r = np.correlate(segment, template, "valid") / norm
    peaks, _ = signal.find_peaks(r)
    if not len(peaks):
        return None
    # The best match, unless a pulse well before it matches nearly as well. Peaks
    # next to the best one are the same pulse, shifted by one period of its ringing.
    k = int(peaks[np.argmax(r[peaks])])
    earlier = peaks[(peaks + lag_min <= EARLIER * (k + lag_min)) & (r[peaks] > FIRST_PEAK * r[k])]
    if len(earlier):
        k = int(earlier[0])
    a, b, c = r[k - 1], r[k], r[k + 1]
    shift = 0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c < 0 else 0.0
    return lag_min + k + float(shift), float(b)


def _march(y: np.ndarray, rate: int, period: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Locate the pulses from the strongest one outwards.

    Returns:
        The positions of the pulses in samples, the periods between them (with
        fractions) and the correlation of each pair of neighbours.
    """
    half = max(2, int(HALF_WIDTH * period))
    squares = np.concatenate(([0.0], np.cumsum(y**2)))
    centre = np.arange(len(y))
    energy = squares[np.minimum(centre + half + 1, len(y))] - squares[np.maximum(centre - half, 0)]
    start = int(np.argmax(np.abs(y)))
    sides = []
    for sign in (-1, 1):
        marks, lags, matches, mark = [], [], [], start
        while True:
            found = _step(y, energy, mark, period, sign)
            if found is None:
                break
            lag, match = found
            mark += sign * int(round(lag))
            marks.append(mark)
            lags.append(lag)
            matches.append(match)
        sides.append((marks, lags, matches))
    (marks_b, lags_b, matches_b), (marks_f, lags_f, matches_f) = sides
    marks = np.array(marks_b[::-1] + [start] + marks_f)
    return marks, np.array(lags_b[::-1] + lags_f), np.array(matches_b[::-1] + matches_f)


def cycles(x: np.ndarray, rate: int) -> dict:
    """Locate the cycles of one sound event.

    Returns:
        A dict with ``marks`` (positions of the pulses in samples), ``periods_s``,
        ``match`` (correlation of each pulse with the next) and ``amplitudes``
        (peak-to-peak value around each pulse), or None if no period was found.
    """
    sos = signal.butter(2, BAND_HZ, "bandpass", fs=rate, output="sos")
    y = signal.sosfiltfilt(sos, x - x.mean())
    period = _coarse_period(y, rate)
    if not np.isfinite(period):
        return None
    for _ in range(3):  # the usual period of one pass is the guess of the next
        marks, lags, match = _march(y, rate, period)
        good = lags[match >= MIN_MATCH]
        if len(good) < 3:
            break
        new = float(np.median(good))
        if abs(new - period) < 0.02 * period:
            break
        period = new
    if len(marks) < 2:
        return None
    # Each pulse owns the samples up to half-way to its neighbours.
    edges = np.concatenate(([marks[0] - lags[0] / 2], (marks[:-1] + marks[1:]) / 2,
                            [marks[-1] + lags[-1] / 2]))  # fmt: skip
    edges = np.clip(np.round(edges).astype(int), 0, len(y))
    amplitudes = np.array([np.ptp(y[a:b]) if b > a else 0.0 for a, b in zip(edges, edges[1:])])
    return {"marks": marks, "periods_s": lags / rate, "match": match, "amplitudes": amplitudes}


def measure_cycles(x: np.ndarray, rate: int) -> dict:
    """Return the cycle-by-cycle features of one sound event.

    ``pulsed`` is 0 if the cycles do not match their neighbours well enough; the
    features are then NaN, because the positions of the pulses cannot be trusted.
    Such a sound may be noise, a rough pulse train or a recording in a loud room.
    """
    nan = float("nan")
    out = {"pulsed": 0, "cycles": 0, "cycle_match": nan, "f0_hz": nan, "glide_st": nan,
           "jitter": nan, "shimmer": nan, "jitter_median": nan, "jump_share": nan,
           "rate_range": nan}  # fmt: skip
    found = cycles(x, rate)
    if found is None:
        return out
    periods, match, amplitudes = found["periods_s"], found["match"], found["amplitudes"]
    good = match >= MIN_MATCH
    out["cycles"] = int(good.sum())
    out["cycle_match"] = float(np.median(match))
    if good.sum() < MIN_CYCLES or good.mean() < MIN_SHARE or out["cycle_match"] < USUAL_MATCH:
        return out
    out["pulsed"] = 1
    out["f0_hz"] = float(1.0 / np.median(periods[good]))
    out.update(period_changes(periods, good))
    # amplitudes[k] and amplitudes[k + 1] are the pulses at both ends of period k.
    out["shimmer"] = float(
        np.abs(np.diff(amplitudes))[good].mean() / amplitudes[np.r_[good, False] | np.r_[False, good]].mean()
    )  # fmt: skip
    times = (found["marks"][:-1] + found["marks"][1:])[good] / (2 * rate)
    out["glide_st"] = _glide(times, 12 * np.log2(1.0 / periods[good]))
    return out


def period_changes(periods: np.ndarray, good: np.ndarray | None = None) -> dict:
    """Return how the period changes from cycle to cycle and over the event.

    The mean change (``jitter``) mixes three things that sound different, so
    they are also given apart: the usual change (``jitter_median``), the share of
    changes that are jumps by more than half a cycle (``jump_share``), and how far
    the rate moves in the course of the event (``rate_range``, the largest over
    the smallest moving median of the periods).

    Args:
        periods: The periods in order.
        good: Which of them can be trusted; all by default. Differences are
            taken between neighbours that both can.
    """
    nan = float("nan")
    out = {"jitter": nan, "jitter_median": nan, "jump_share": nan, "rate_range": nan}
    good = np.ones(len(periods), bool) if good is None else good
    pairs = np.flatnonzero(good[:-1] & good[1:])
    if len(pairs):
        change = np.abs(np.diff(periods))[pairs]
        mean = periods[good].mean()
        out["jitter"] = float(change.mean() / mean)
        out["jitter_median"] = float(np.median(change) / mean)
        local = []
        for k in pairs:  # the pair shares the pulse between periods k and k + 1
            around = slice(max(0, k + 1 - LOCAL_CYCLES), k + 1 + LOCAL_CYCLES)
            local.append(np.median(periods[around][good[around]]))
        out["jump_share"] = float((change > JUMP * np.array(local)).mean())
    trusted = periods[good]
    if len(trusted) >= 2 * WINDOW_CYCLES:  # at least two windows that do not overlap
        windows = np.lib.stride_tricks.sliding_window_view(trusted, WINDOW_CYCLES)
        medians = np.median(windows, axis=1)
        out["rate_range"] = float(medians.max() / medians.min())
    return out


def _glide(times: np.ndarray, semitones: np.ndarray) -> float:
    """Return the change of pitch over the span of ``times``, from the median slope."""
    dt = times[None, :] - times[:, None]
    upper = dt > 0
    if not upper.any():
        return float("nan")
    slope = np.median((semitones[None, :] - semitones[:, None])[upper] / dt[upper])
    return float(slope * (times[-1] - times[0]))
