"""Prepare a blind listening test: numbered sounds, a page to score them, and a key.

Usage: python3 scripts/prepare_blind_test.py configs/blind_example.yaml [--output outputs/blind]

Writes two folders:

- <output>/<name>/: listen.html (all the listener needs, in one file) and the
  same sounds as numbered WAV files. Nothing here tells what a number is.
- <output>/<name>_key/: key.csv says what each number is, with its features and
  what the rule of compare_features.py makes of it, and meta.json how it was
  made. The listener opens it after scoring.

Only counts and checksums are printed, so that the listener may run it.

The config lists the sounds. Each has a unique "name", a "group" for the report
and one source:

- aperture: settings of ApertureConfig, on top of "base"
- wav and index: a sound of a file in which silence separates the sounds,
  counted from 1 as in sounds/listening/labels.csv
- fsd50k: split, clip and event (from 0) of a recording; for local listening
  only, do not commit or publish the page if it holds recordings

"repeats" names sounds that are played a second time under another number, to
see how steady the scores are. "seed" sets the order.
"""

import argparse
import base64
import csv
import hashlib
import io
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import yaml
from scipy import signal
from scipy.io import wavfile

import likeness
from aperture_model import ApertureConfig, add_hiss, simulate
from audio_metrics import measure, spectral_centroid
from audio_synth import AudioConfig, condition, flow_derivative, resample
from cycle_metrics import measure_cycles

PAGE = Path(__file__).with_name("blind_test_page.html")
SCREEN = Path("docs/likeness/features/summary.json")
FSD50K = Path("data/fsd50k")
AUDIO = AudioConfig(skip_ms=0.0)
RATE = AUDIO.sample_rate
SILENCE_S = 0.3  # around every sound; wireless headphones may swallow the first moment
EDGE_S = 0.05  # kept around an event of a recording
FADE_S = 0.01  # at the ends of a sound that is cut out of a file
MIN_DISTANCE = 5  # places between a sound and its repeat
FEATURES = [
    "duration_s", "pulsed", "f0_hz", "glide_st", "rate_range", "jitter", "jitter_median",
    "jump_share", "shimmer", "pulse_modulation", "crest_factor", "periodicity", "centroid_hz",
]  # fmt: skip


def features(x: np.ndarray, rate: int) -> dict:
    """Return the features of compare_features.py for one sound."""
    return {"duration_s": len(x) / rate, **measure_cycles(x, rate), **measure(x, rate),
            "centroid_hz": spectral_centroid(x, rate)}  # fmt: skip


def verdict(values: dict, screen: dict) -> str:
    """Return what the rule makes of a sound: dropped, one_below, kept or not_measured."""
    if not values["pulsed"]:
        return "not_measured"
    below = int(values["jitter"] < screen["jitter_below"])
    below += int(values["shimmer"] < screen["shimmer_below"])
    return ("kept", "one_below", "dropped")[below]


def load_sound(sound: dict, base: dict) -> tuple[np.ndarray, dict, str]:
    """Return the samples at RATE, the features and a description of the source."""
    if "aperture" in sound:
        config = ApertureConfig(**{**base, **sound["aperture"]})
        dt, _, flow = simulate(config, RATE)
        x = resample(flow_derivative(flow, dt), dt, AUDIO)
        x = condition(add_hiss(x, flow, config), AUDIO)
        return x, features(x, RATE), json.dumps({**base, **sound["aperture"]}, sort_keys=True)
    if "wav" in sound:
        x, rate = likeness.read_audio(Path(sound["wav"]))
        parts, k = likeness.split_silence(x, rate), sound["index"] - 1
        source, margin = f"{sound['wav']}#{sound['index']}", 0
    else:
        item = sound["fsd50k"]
        with zipfile.ZipFile(FSD50K / f"{item['split']}_audio_joined.zip") as archive:
            data = archive.read(f"FSD50K.{item['split']}_audio/{item['clip']}.wav")
        x, rate = likeness.read_audio(data)
        parts, k = likeness.split_events(x, rate), item["event"]
        source = f"FSD50K {item['split']} {item['clip']}#{item['event']}"
        margin = round(EDGE_S * rate)
    if not 0 <= k < len(parts):
        raise SystemExit(f"{sound['name']}: {source} has {len(parts)} sounds")
    a, b = parts[k]
    values = features(x[a:b], rate)
    x = x[max(0, a - margin) : b + margin].copy()
    if rate != RATE:
        x = signal.resample_poly(x, RATE, rate)
    fade = round(FADE_S * RATE)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(fade) / fade)
    x[:fade] *= ramp
    x[-fade:] *= ramp[::-1]
    return x, values, source


def play_order(names: list[str], repeats: list[str], seed: int) -> list[tuple[str, int]]:
    """Return a random order of (name, 1 or 2) that keeps repeats apart."""
    items = [(name, 1) for name in names] + [(name, 2) for name in repeats]
    rng = np.random.default_rng(seed)
    for _ in range(10000):
        order = [items[k] for k in rng.permutation(len(items))]
        place = {item: k for k, item in enumerate(order)}
        if all(abs(place[name, 2] - place[name, 1]) >= MIN_DISTANCE for name in repeats):
            # "2" is the one that is heard later.
            heard, result = set(), []
            for name, _ in order:
                result.append((name, 2 if name in heard else 1))
                heard.add(name)
            return result
    raise SystemExit("too few sounds to keep the repeats apart")


def wav_bytes(x: np.ndarray) -> bytes:
    """Return a 16-bit WAV file of samples within -1 and 1."""
    file = io.BytesIO()
    wavfile.write(file, RATE, np.round(x * 32767).astype(np.int16))
    return file.getvalue()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/blind"))
    args = parser.parse_args()

    text = args.config.read_bytes()
    raw = yaml.safe_load(text)
    names = [sound["name"] for sound in raw["sounds"]]
    repeats = raw.get("repeats") or []
    if len(set(names)) < len(names) or not set(repeats) <= set(names):
        raise SystemExit("the names must be unique and the repeats must be among them")
    listen, hidden = args.output / raw["name"], args.output / f"{raw['name']}_key"
    if listen.exists() or hidden.exists():
        raise SystemExit(f"{listen} or its key exists; a test that was heard is not overwritten")
    screen = json.loads(SCREEN.read_text())["screen"]

    sounds = {}
    for sound in raw["sounds"]:
        x, values, source = load_sound(sound, raw.get("base") or {})
        sounds[sound["name"]] = {"x": x / x.std(), "values": values, "source": source,
                                 "group": sound["group"]}  # fmt: skip
    # All sounds have the same RMS, and the one with the highest peak just fits.
    gain = AUDIO.peak / max(np.abs(sound["x"]).max() for sound in sounds.values())
    silence = np.zeros(round(SILENCE_S * RATE))

    rows, files = [], []
    for number, (name, take) in enumerate(play_order(names, repeats, raw["seed"]), start=1):
        sound = sounds[name]
        data = wav_bytes(np.concatenate([silence, gain * sound["x"], silence]))
        files.append(data)
        rows.append({
            "number": number, "name": name, "take": take, "group": sound["group"],
            "verdict": verdict(sound["values"], screen),
            **{key: sound["values"][key] for key in FEATURES},
            "source": sound["source"], "sha256": hashlib.sha256(data).hexdigest(),
        })  # fmt: skip

    noise = np.random.default_rng(0).standard_normal(2 * RATE)
    noise = signal.sosfilt(signal.butter(1, 500.0, fs=RATE, output="sos"), noise)
    level = wav_bytes(np.clip(gain * noise / noise.std(), -1.0, 1.0))
    data = {
        "name": raw["name"],
        "sounds": [base64.b64encode(file).decode() for file in files],
        "level": base64.b64encode(level).decode(),
    }
    page = PAGE.read_text().replace("__DATA__", json.dumps(data))

    listen.mkdir(parents=True)
    hidden.mkdir(parents=True)
    (listen / "listen.html").write_text(page)
    for number, file in enumerate(files, start=1):
        (listen / f"{number:02d}.wav").write_bytes(file)
    with open(hidden / "key.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    meta = {
        "name": raw["name"],
        "commit": os.environ.get("GIT_COMMIT") or "unknown",
        "config_sha256": hashlib.sha256(text).hexdigest(),
        "jitter_below": screen["jitter_below"],
        "shimmer_below": screen["shimmer_below"],
        "gain": gain,
    }
    (hidden / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{len(rows)} numbered sounds -> {listen}/listen.html")
    print(f"key, not for the listener -> {hidden}/")
    print(f"sha256 of the config {meta['config_sha256']}")
    for path in (hidden / "key.csv", listen / "listen.html"):
        print(f"sha256 of {path.name} {hashlib.sha256(path.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
