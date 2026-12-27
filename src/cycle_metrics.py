"""Cycle-by-cycle features of a pulsed sound: rate, glide, jitter, shimmer and jumps.

The frame-wise pitch of ``audio_metrics`` needs a regular sound; it fails on the
irregular pulse trains that sound most like a fart. Here every cycle is located
by matching the waveform around the last few pulses with the waveform that
follows, so that the periods are known one by one, however much they vary. The
period around which the next pulse is searched follows the sound, as the rate
of a real recording can move by a factor of two within one event.

``scripts/check_features.py`` verifies the features with sounds of known jitter.
"""

from statistics import median  # faster than np.median for a few values

import numpy as np
from scipy import signal

BAND_HZ = (30.0, 3000.0)  # the waveform is matched in this band
RATE_HZ = (25.0, 700.0)  # cycle rates that are searched
SEARCH = (0.4, 2.4)  # the next pulse is searched at these multiples of the recent period
RECENT_CYCLES = 7  # the recent period is the median of so many cycles
HALF_WIDTH = 0.35  # of the recent period: half the length of the matched waveform
NEW_WEIGHT = 0.3  # of the newest pulse in the running mean that the waveform is matched with
QUIET = 0.003  # what has less than this share of the energy of a pulse matches less
LAG_PENALTY = 0.3  # taken off the match per octave between the distance and the recent period
EARLIER = 0.65  # a match this much earlier than the best one is another pulse
EARLIER_MATCH = 0.8  # and is taken if it is at least this close to the best one
VALLEY = 0.3  # and if the energy before it falls below this share of its own
VALLEY_WIDTH = 0.175  # of the distance to it: half the window in which the energy is taken
FAINT = 0.05  # of the usual size: fainter marks at both ends are not pulses
FIRST_PEAK = 0.85  # the first match this close to the best one is taken
MIN_MATCH = 0.5  # weaker matches are not counted as cycles
MIN_CYCLES = 8
MIN_SHARE = 0.6  # of the steps that must match, for the sound to count as pulsed
# The usual match of a sound that counts as pulsed. On sounds of known jitter the
# result is right for 88-98 % of the sounds above 0.9 and for 9-44 % below; a
# room or noise then adds 0.03 to 0.16 to the jitter (scripts/check_features.py).
USUAL_MATCH = 0.9
BURST_HZ = 20.0  # slower changes of the loudness are not bursts
BURST_DEPTH = 0.28  # least variation of the loudness, relative to its mean, to look for bursts
BURST_SCALES = (1, 2, 4, 8)  # the loudness is averaged over these multiples of the period
BURST_PROMINENCE = 0.3  # least drop between two bursts, relative to the usual height
BURST_SPREAD = 0.35  # largest spread of the distances of the bursts, relative to the median
BURST_FROM = 1.5  # bursts are at least this multiple of the period of the waveform apart
UNEVEN = 0.3  # largest correlation of the sizes of neighbours that vary pulse by pulse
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


def _coarse_period(y: np.ndarray, rate: int) -> tuple[float, bool]:
    """Return a first guess of the period in samples, and whether it is in doubt.

    The waveform repeats at the rate of the pulses, but also at the frequency
    at which each pulse rings (a room, a pipe). So the period of the waveform
    is taken first. If the loudness, averaged over that period, still comes in
    bursts, the bursts are the pulses and the shorter period was their ringing.
    Bursts without a regular distance leave the question open: they may also be
    pulses of uneven size. Then the period of the waveform is returned as a
    doubtful one, for ``cycles`` to check. The period is NaN if there is none.
    """
    low, high = int(rate / RATE_HZ[1]), min(int(rate / RATE_HZ[0]), len(y) - 1)
    waveform, _ = _first_peak(_autocorrelation(y), low, high)
    period = waveform
    slow = signal.butter(2, BURST_HZ, "highpass", fs=rate, output="sos")
    for _ in range(3):
        if not np.isfinite(period):
            break
        loudness = _loudness(y, int(round(period)))
        if signal.sosfiltfilt(slow, loudness).std() < BURST_DEPTH * loudness.mean():
            break
        period = _burst_period(y, period, high)
    return (period, False) if np.isfinite(period) else (waveform, True)


def _around(y: np.ndarray, mark: int, half: int) -> np.ndarray:
    """Return the 2 half + 1 samples centred on ``mark``, zero outside the signal."""
    out = np.zeros(2 * half + 1)
    begin, end = max(0, mark - half), min(len(y), mark + half + 1)
    out[begin - mark + half : end - mark + half] = y[begin:end]
    return out


def _rises(squares: np.ndarray, mark: int, lag: int) -> bool:
    """Tell whether the sound falls quiet after the pulse at ``mark`` and rises again at ``lag``.

    The ringing of a pulse repeats its waveform too, but only dies away.
    """
    width = max(1, int(VALLEY_WIDTH * lag))
    at = np.arange(mark, mark + lag + 1)
    energy = squares[np.minimum(at + width + 1, len(squares) - 1)]
    energy = energy - squares[np.maximum(at - width, 0)]
    return bool(energy.min() <= VALLEY * energy[-1])


def _step(
    y: np.ndarray, squares: np.ndarray, mark: int, template: np.ndarray, period: float, least: int
) -> float | None:
    """Find the pulse after the one at ``mark``.

    Args:
        y: The signal.
        squares: Running sum of its squares, one longer than ``y``.
        mark: Position of the last pulse.
        template: The usual waveform around a pulse, centred, at least as long as needed.
        period: The recent period in samples.
        least: Shortest period that is searched, in samples.

    Returns:
        The distance to the next pulse in samples (with a fraction), or None if
        the search would leave the signal.
    """
    middle = len(template) // 2
    half = min(max(2, int(HALF_WIDTH * period)), middle)
    lag_min = max(least, int(SEARCH[0] * period))
    lag_max = min(int(np.ceil(SEARCH[1] * period)), len(y) - 1 - mark - half)
    if mark + lag_min - half < 0 or lag_max < lag_min + 3:
        return None
    template = template[middle - half : middle + half + 1]
    own = float(template @ template)
    lags = np.arange(lag_min, lag_max + 1)
    energy = squares[mark + lags + half + 1] - squares[mark + lags - half]
    segment = y[mark - half + lag_min : mark + half + lag_max + 1]
    r = np.correlate(segment, template, "valid")
    r /= np.sqrt(own * np.maximum(energy, QUIET * own)) + 1e-20
    peaks, _ = signal.find_peaks(r)
    if not len(peaks):
        return None
    # The best match, at a distance close to the recent period if there is a
    # choice. A pulse well before it is not skipped if it matches nearly as well;
    # peaks next to the best one are the same pulse, shifted by its ringing, and
    # peaks without a quiet moment before them are the ringing of the last one.
    k = int(peaks[np.argmax(r[peaks] - LAG_PENALTY * np.abs(np.log2(lags[peaks] / period)))])
    earlier = peaks[(lags[peaks] <= EARLIER * lags[k]) & (r[peaks] > EARLIER_MATCH * r[k])]
    earlier = [j for j in earlier if _rises(squares, mark, int(lags[j]))]
    if earlier:
        k = int(max(earlier, key=lambda j: r[j]))
    a, b, c = r[k - 1], r[k], r[k + 1]
    shift = 0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c < 0 else 0.0
    return float(lags[k] + np.clip(shift, -0.5, 0.5))


def _march(y: np.ndarray, start: int, period: float, rate: int) -> list[float]:
    """Return the positions of the pulses after the one at ``start``, one by one.

    The period follows the last cycles. The waveform is a running mean over the
    last pulses, so that one odd pulse does not lead the search astray.
    """
    squares = np.concatenate(([0.0], np.cumsum(y**2)))
    half = int(np.ceil(HALF_WIDTH * min(SEARCH[1] * period, rate / RATE_HZ[0])))
    template = _around(y, start, half)
    size = np.sqrt(template @ template) + 1e-20
    position, recent, positions = float(start), [period], []
    least = int(rate / RATE_HZ[1])
    while True:
        mark = int(round(position))
        lag = _step(y, squares, mark, template, median(recent[-RECENT_CYCLES:]), least)
        if lag is None:
            return positions
        position = mark + lag
        positions.append(position)
        recent.append(lag)
        newest = _around(y, int(round(position)), half)
        newest *= size / (np.sqrt(newest @ newest) + 1e-20)
        template = (1 - NEW_WEIGHT) * template + NEW_WEIGHT * newest


def _locate(y: np.ndarray, rate: int, period: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Locate the pulses from the strongest one outwards.

    Args:
        y: The signal.
        rate: Its sample rate.
        period: A first guess of the period in samples.

    Returns:
        The positions of the pulses in samples, the periods between them (with
        fractions) and the correlation of each pair of neighbours.
    """
    start = int(np.argmax(np.abs(y)))
    for _ in range(3):  # the period around the start in one pass is the guess of the next
        before = _march(y[::-1], len(y) - 1 - start, period, rate)[::-1]
        exact = np.array(
            [len(y) - 1 - p for p in before] + [float(start)] + _march(y, start, period, rate)
        )
        lags, marks = np.diff(exact), np.round(exact).astype(int)
        match = np.array([_likeness(y, marks, lags, k) for k in range(len(lags))])
        near = slice(max(0, len(before) - 5), len(before) + 5)
        good = lags[near][match[near] >= MIN_MATCH]
        if len(good) < 3 or abs(np.median(good) - period) < 0.02 * period:
            break
        period = float(np.median(good))
    return marks, lags, match


def _likeness(y: np.ndarray, marks: np.ndarray, lags: np.ndarray, k: int) -> float:
    """Return the correlation of the waveforms around pulses ``k`` and ``k + 1``."""
    half = max(2, int(HALF_WIDTH * median(lags[max(0, k - 2) : k + 3].tolist())))
    a, best = _around(y, marks[k], half), 0.0
    for shift in (-1, 0, 1):  # the positions are rounded to samples
        b = _around(y, marks[k + 1] + shift, half)
        best = max(best, float(a @ b / np.sqrt((a @ a) * (b @ b) + 1e-40)))
    return best


def _pulse_by_pulse(sizes: np.ndarray) -> bool:
    """Tell whether the sizes vary from pulse to pulse, and not in slow swells.

    The ends, where a sound fades in and out, are left out.
    """
    middle = sizes[len(sizes) // 8 : len(sizes) - len(sizes) // 8]
    if len(middle) < 4 or middle.std() == 0.0:
        return False
    return bool(np.corrcoef(middle[:-1], middle[1:])[0, 1] < UNEVEN)


def cycles(x: np.ndarray, rate: int) -> dict | None:
    """Locate the cycles of one sound event.

    Returns:
        A dict with ``marks`` (positions of the pulses in samples), ``periods_s``,
        ``match`` (correlation of each pulse with the next) and ``amplitudes``
        (peak-to-peak value around each pulse), or None if no period was found.
    """
    sos = signal.butter(2, BAND_HZ, "bandpass", fs=rate, output="sos")
    y = signal.sosfiltfilt(sos, x - x.mean())
    period, doubtful = _coarse_period(y, rate)
    if not np.isfinite(period):
        return None
    marks, lags, match = _locate(y, rate, period)
    if len(marks) < 2:
        return None
    # Each pulse owns the samples up to half-way to its neighbours.
    edges = np.concatenate(([marks[0] - lags[0] / 2], (marks[:-1] + marks[1:]) / 2,
                            [marks[-1] + lags[-1] / 2]))  # fmt: skip
    edges = np.clip(np.round(edges).astype(int), 0, len(y))
    amplitudes = np.array([np.ptp(y[a:b]) if b > a else 0.0 for a, b in zip(edges, edges[1:])])
    # The march goes on into the ringing of the last pulse and the silence at the ends.
    loud = np.flatnonzero(amplitudes >= FAINT * np.median(amplitudes))
    first, last = loud[0], loud[-1]
    if last == first or (doubtful and not _pulse_by_pulse(amplitudes[first : last + 1])):
        return None
    return {
        "marks": marks[first : last + 1], "periods_s": lags[first:last] / rate,
        "match": match[first:last], "amplitudes": amplitudes[first : last + 1],
    }  # fmt: skip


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
