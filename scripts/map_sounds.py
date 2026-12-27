"""Milestone 3a: sweep the self-oscillating valve and sort the sounds (CPU only).

The kinds of sound, the axes and the predictions were set in issue #10 before the
model was run. Each part is independent of the others, so they can run side by side:

  docker compose run --rm sim python3 scripts/map_sounds.py tone --threads 4

writes ``outputs/m3a_map/tone.json``.
"""

import argparse
import dataclasses
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from audio_synth import AudioConfig, flow_derivative, resample
from cycle_metrics import measure_cycles
from ti_runtime import init_taichi_cpu
from valve_model import ValveBatch, ValveConfig

DT = 1.0 / 384000.0
SETTLE_S, WATCH_S = 0.3, 0.2
CHUNK = 128  # valves whose signals are held in memory at once
KINDS = ("closed", "leak", "open", "closing")
LEAST_FLOW = 1e-6  # m^3/s, below which the valve counts as closed
LEAST_SWING = 0.05  # of the mean flow, below which the valve only leaks
SHUT_FLOW, SHUT_SHARE = 0.01, 0.02  # of the largest flow, and of the time

PRESSURES = np.linspace(500.0, 8000.0, 31)
AXES = {
    "tone": {"pressure_pa": PRESSURES, "closing_pressure_pa": np.linspace(-1000.0, 4000.0, 26)},
    "stiffness": {"pressure_pa": PRESSURES, "frequency_hz": np.linspace(80.0, 300.0, 23)},
    "pocket": {"pressure_pa": PRESSURES, "pocket_ml": np.geomspace(5.0, 200.0, 17)},
    "tissue": {
        "damping_ratio": np.geomspace(0.02, 0.4, 20),
        "coupling": np.geomspace(0.05, 3.0, 20),
    },
    "tissue_6kpa": {
        "damping_ratio": np.geomspace(0.02, 0.4, 20),
        "coupling": np.geomspace(0.05, 3.0, 20),
    },
}
FIXED = {"tissue_6kpa": {"pressure_pa": 6000.0}}


def classify(flow: np.ndarray) -> tuple[str, float, float]:
    """Return the kind of sound, the swing of the flow and the share of the time it is shut."""
    mean, swing = flow.mean(), np.ptp(flow)
    if mean < LEAST_FLOW:
        return "closed", 0.0, 1.0
    shut = float((flow < SHUT_FLOW * flow.max()).mean())
    if swing < LEAST_SWING * mean:
        return "leak", float(swing / mean), shut
    return ("closing" if shut >= SHUT_SHARE else "open"), float(swing / mean), shut


def describe(flow: np.ndarray, dt: float) -> dict:
    """Return the kind of a sound and its features, taken from dQ/dt as for the recordings."""
    kind, swing, shut = classify(flow)
    result = {"kind": kind, "swing": swing, "shut": shut, "flow_l_s": float(flow.mean() * 1e3)}
    if kind in ("open", "closing"):
        audio = AudioConfig()
        sound = resample(flow_derivative(flow, dt), dt, audio)
        features = measure_cycles(sound, audio.sample_rate)
        names = ("f0_hz", "jitter", "jitter_median", "shimmer")
        result.update({name: float(features[name]) for name in names})
    return result


def sweep(configs: list[ValveConfig]) -> list[dict]:
    """Return the kind and the features of the steady sound of every valve."""
    results = []
    for first in range(0, len(configs), CHUNK):
        batch = ValveBatch(configs[first : first + CHUNK], DT, 64)
        batch.run(SETTLE_S)
        batch.every = 2
        signals = batch.run(WATCH_S)
        results += [describe(flow, signals["dt"]) for flow in signals["flow"]]
    return results


def hysteresis() -> list[dict]:
    """Return the pressures at which the sound starts and stops on a slow ramp."""
    peak, half = 8000.0, 1.5
    tones = np.linspace(0.0, 3200.0, 9)
    configs = [
        ValveConfig(pressure_pa=peak, closing_pressure_pa=float(c), hold_volume=1.0) for c in tones
    ]
    every = 16
    n = round(2.0 * half / (DT * every))
    drive = 1.0 - np.abs(np.linspace(-1.0, 1.0, n + 1))
    signals = ValveBatch(configs, DT, every).run(2.0 * half, drive)
    window = round(0.025 / signals["dt"])
    results = []
    for tone, flow in zip(tones, signals["flow"]):
        blocks = flow[: len(flow) // window * window].reshape(-1, window)
        level = peak * drive[window // 2 :: window][: len(blocks)]
        mean = blocks.mean(axis=1)
        on = (mean > LEAST_FLOW) & (np.ptp(blocks, axis=1) > LEAST_SWING * mean)
        flowing = mean > LEAST_FLOW
        row = {"closing_pressure_pa": float(tone)}
        for name, mask in (("sound", on), ("flow", flowing)):
            k = np.nonzero(mask)[0]
            row[f"{name}_starts_pa"] = float(level[k[0]]) if len(k) else None
            row[f"{name}_stops_pa"] = float(level[k[-1]]) if len(k) else None
        results.append(row)
    return results


def one_mass() -> list[dict]:
    """Compare one mass on a constant flow with one mass on a soft pocket of gas."""
    rigid = {"coupling": 1000.0, "hold_volume": 1.0}
    rows = [
        ("constant flow", q, {"feed_inertance": 1e4, "feed_resistance": 1e8, "pressure_pa": q * 1e5})
        for q in (0.1, 0.2, 0.3, 0.5, 0.7, 1.0)
    ]
    rows += [("soft pocket", p, {"pressure_pa": p}) for p in (1500.0, 2800.0, 4000.0, 6000.0, 8000.0)]
    results = sweep([ValveConfig(**rigid, **changes) for _, _, changes in rows])
    return [{"feed": a, "value": b, **r} for (a, b, _), r in zip(rows, results)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("part", choices=[*AXES, "hysteresis", "one_mass"])
    parser.add_argument("--threads", type=int)
    parser.add_argument("--output", type=Path, default=Path("outputs/m3a_map"))
    args = parser.parse_args()
    init_taichi_cpu(args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    began = time.time()

    meta = {"part": args.part, "commit": os.environ.get("GIT_COMMIT") or "unknown", "dt_s": DT}
    if args.part in AXES:
        axes = AXES[args.part]
        base = ValveConfig(hold_volume=1.0, **FIXED.get(args.part, {}))
        points = list(itertools.product(*axes.values()))
        configs = [
            dataclasses.replace(base, **{k: float(v) for k, v in zip(axes, point)})
            for point in points
        ]
        meta["base"] = dataclasses.asdict(base)
        meta["axes"] = {name: values.tolist() for name, values in axes.items()}
        rows = sweep(configs)
        count = {kind: sum(r["kind"] == kind for r in rows) for kind in KINDS}
        print(f"{args.part}: {count}")
    else:
        rows = hysteresis() if args.part == "hysteresis" else one_mass()
        for row in rows:
            print(args.part, json.dumps(row))
    path = args.output / f"{args.part}.json"
    path.write_text(json.dumps({**meta, "rows": rows}, indent=1) + "\n")
    print(f"-> {path} ({time.time() - began:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
