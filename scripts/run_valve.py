"""Make the sounds of the self-oscillating valve (CPU only).

Usage: python3 scripts/run_valve.py configs/m3a_sounds.yaml
"""

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml

from aperture_model import sound_level_db
from audio_metrics import measure
from audio_synth import AudioConfig, condition, flow_derivative, resample, write_wav
from cycle_metrics import measure_cycles
from ti_runtime import init_taichi_cpu
from valve_model import ValveBatch, ValveConfig
from visualizer import save_aperture_trial

DT = 1.0 / 384000.0
GAP_S = 0.5  # silence between the variants in all.wav
LEAST_FLOW = 1e-6  # m^3/s; the event ends when the flow stays below
TAIL_S = 0.03  # kept after the end of the flow


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path, help="default: outputs/<name>")
    args = parser.parse_args()

    raw = yaml.safe_load(args.config.read_text())
    out = args.output or Path("outputs") / raw["name"]
    out.mkdir(parents=True, exist_ok=True)
    commit = os.environ.get("GIT_COMMIT") or "unknown"
    audio = AudioConfig(skip_ms=0.0)
    rate = audio.sample_rate
    names = list(raw["variants"])
    configs = [ValveConfig(**{**raw.get("base", {}), **raw["variants"][n]}) for n in names]

    init_taichi_cpu()
    signals = ValveBatch(configs, DT, 2).run(raw["duration_ms"] * 1e-3)
    dt = signals["dt"]
    summary, sounds, panels = {}, [], []
    gap = np.zeros(int(GAP_S * rate))
    print(f"{'variant':<14}{'s':>6}{'mL':>6}{'dB@1m':>7}{'Hz':>6}{'glide':>7}{'jitter':>8}{'pulse':>7}")
    for k, (name, config) in enumerate(zip(names, configs), start=1):
        flow, gaps = signals["flow"][k - 1], np.minimum(signals["gap1"], signals["gap2"])[k - 1]
        flowing = np.nonzero(flow > LEAST_FLOW)[0]
        if not len(flowing):
            print(f"{name:<14} stays closed")
            continue
        end = min(len(flow), flowing[-1] + round(TAIL_S / dt))
        flow, gaps = flow[:end], gaps[:end]
        x = condition(resample(flow_derivative(flow, dt), dt, audio), audio)
        write_wav(out / f"{k:02d}_{name}.wav", x, audio)
        cycles = measure_cycles(x, rate)
        result = {
            **measure(x, rate),
            **{key: float(cycles[key]) for key in ("f0_hz", "glide_st", "jitter", "shimmer")},
            "duration_s": float((flowing[-1] - flowing[0]) * dt),
            "gas_volume_ml": float(flow.sum() * dt * 1e6),
            "level_db_at_1m": sound_level_db(x),
        }
        summary[name] = {"config": dataclasses.asdict(config), **result}
        sounds += [x, gap]  # not normalized: the difference in loudness is a result
        panels.append((f"{k}. {name}", dt, np.maximum(gaps, 0.0), x))
        print(
            f"{name:<14}{result['duration_s']:6.2f}{result['gas_volume_ml']:6.0f}"
            f"{result['level_db_at_1m']:7.0f}{result['f0_hz']:6.0f}{result['glide_st']:7.1f}"
            f"{result['jitter']:8.3f}{result['pulse_modulation']:7.2f}"
        )

    write_wav(out / "all.wav", np.concatenate(sounds[:-1]), audio)
    meta = {"name": raw["name"], "commit": commit, "variants": summary}
    (out / "summary.json").write_text(json.dumps(meta, indent=2) + "\n")
    caption = f"{raw['name']}, commit {commit}: self-oscillating valve, quasi-steady flow"
    save_aperture_trial(out / "trial.png", panels, rate, caption)
    print(f"-> {out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
