"""Compare sounds with public recordings through a pretrained audio classifier.

The classifier is CNN14 of PANNs, trained on AudioSet. Two numbers come out of
it for each sound: the output of the class "Fart", and an embedding that is
compared with the embeddings of real recordings.
"""

import csv
import io
import math
from pathlib import Path

import numpy as np
import soundfile
import torch
from scipy import signal

import panns_cnn14

FART_MID = "/m/02_nn"  # AudioSet identifier of the class "Fart"
MAX_EVENT_S = 10.0  # the classifier was trained on 10 s clips


def read_audio(source) -> tuple[np.ndarray, int]:
    """Read a file (path or bytes) as mono float64."""
    if isinstance(source, bytes):
        source = io.BytesIO(source)
    x, rate = soundfile.read(source, dtype="float64", always_2d=True)
    return x.mean(axis=1), rate


def envelope(x: np.ndarray, rate: int, window_s: float = 0.01) -> np.ndarray:
    """Return the running RMS of the signal."""
    n = max(1, int(window_s * rate))
    return np.sqrt(np.convolve(x**2, np.ones(n) / n, "same"))


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return the (start, stop) of each run of True values."""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(np.int8), [0]))))
    return list(zip(edges[::2], edges[1::2]))


def split_events(
    x: np.ndarray, rate: int, gap_s: float = 0.1, min_s: float = 0.05
) -> list[tuple[int, int]]:
    """Split a recording into sound events separated by quiet gaps.

    A sample is loud if the 10 ms RMS exceeds the larger of 25 dB below the peak
    and 3 times the quiet level (the 10th percentile), but never more than 10 dB
    below the peak. Loud runs closer than `gap_s` are joined, and events shorter
    than `min_s` are dropped.
    """
    level = envelope(x, rate)
    peak = level.max()
    if peak <= 0.0:
        return []
    threshold = min(
        max(peak * 10 ** (-25 / 20), 3 * np.percentile(level, 10)), peak * 10 ** (-10 / 20)
    )
    events = []
    for start, stop in _runs(level > threshold):
        if events and start - events[-1][1] < gap_s * rate:
            events[-1] = (events[-1][0], stop)
        else:
            events.append((start, stop))
    return [(a, b) for a, b in events if b - a >= min_s * rate]


def split_silence(x: np.ndarray, rate: int, gap_s: float = 0.3) -> list[tuple[int, int]]:
    """Split a concatenation of sounds at runs of exact zeros of at least `gap_s`."""
    gaps = [(a, b) for a, b in _runs(x == 0.0) if b - a >= gap_s * rate]
    bounds = [0] + [edge for gap in gaps for edge in gap] + [len(x)]
    return [(a, b) for a, b in zip(bounds[::2], bounds[1::2]) if b > a]


def frame(
    x: np.ndarray, rate: int, window_s: float, pad: str, rng: np.random.Generator
) -> np.ndarray:
    """Prepare one event for the classifier.

    The event is resampled to the rate of the classifier, scaled to an RMS of
    0.05 and, if shorter than `window_s`, centred in a window of that length.
    `pad` is "zeros" or "noise" (white noise 60 dB below the event, also under
    the event itself, so that the window has a floor like a recording has).
    """
    target = panns_cnn14.SAMPLE_RATE
    if rate != target:
        divisor = math.gcd(rate, target)
        x = signal.resample_poly(x, target // divisor, rate // divisor)
    x = x[: int(MAX_EVENT_S * target)]
    x = 0.05 * x / (x.std() + 1e-20)
    length = max(len(x), int(window_s * target))
    out = np.zeros(length)
    start = (length - len(x)) // 2
    out[start : start + len(x)] = x
    if pad == "noise":
        out += 0.05e-3 * rng.standard_normal(length)
    elif pad != "zeros":
        raise ValueError(f"unknown pad: {pad}")
    return out


class Classifier:
    """CNN14 with the AudioSet class names."""

    def __init__(self, directory: Path):
        self.model = panns_cnn14.load(str(directory / "Cnn14_mAP=0.431.pth"))
        with open(directory / "class_labels_indices.csv", newline="") as file:
            rows = list(csv.DictReader(file))
        self.names = [row["display_name"] for row in rows]
        self.fart = next(int(row["index"]) for row in rows if row["mid"] == FART_MID)

    def __call__(self, waveform: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the 527 class outputs and the 2048-dimensional embedding of one sound."""
        with torch.no_grad():
            outputs, embedding = self.model(torch.from_numpy(waveform).float()[None])
        return outputs[0].numpy(), embedding[0].numpy()


def auc(positive, negative) -> float:
    """Return the share of (positive, negative) pairs ranked correctly; ties count half."""
    positive, negative = np.asarray(positive, float), np.asarray(negative, float)
    if not len(positive) or not len(negative):
        return float("nan")
    diff = positive[:, None] - negative[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size)


def neighbour_share(
    queries: np.ndarray,
    query_clips: list,
    references: np.ndarray,
    reference_clips: list,
    reference_is_target: np.ndarray,
    k: int = 10,
) -> np.ndarray:
    """Return, for each query, the share of targets among its k nearest references.

    Distance is the cosine of the embeddings. References from the same clip as
    the query are left out, so that a recording is never compared with itself.
    """

    def unit(v):
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-20)

    similarity = unit(queries) @ unit(references).T
    reference_clips = np.asarray(reference_clips, dtype=object)
    shares = []
    for row, clip in zip(similarity, query_clips):
        row = np.where(reference_clips == clip, -np.inf, row)
        nearest = np.argsort(-row)[:k]
        shares.append(reference_is_target[nearest].mean())
    return np.array(shares)
