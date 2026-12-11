"""Listen to prescribed slit motions without running the flow solver (CPU only).

Usage: python3 scripts/try_aperture.py configs/aperture_trial.yaml
"""

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml

from aperture_model import ApertureConfig, add_hiss, simulate, sound_level_db
from audio_metrics import measure
from audio_synth import AudioConfig, condition, flow_derivative, resample, write_wav
from visualizer import save_aperture_trial

GAP_S = 0.5  # silence between the variants in all.wav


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

    summary, sounds, panels = {}, [], []
    gap = np.zeros(int(GAP_S * rate))
    print(f"{'variant':<18}{'pulse':>7}{'r':>7}{'pitch':>8}{'crest':>7}{'mL':>7}{'dB@1m':>7}")
    for k, (name, changes) in enumerate(raw["variants"].items(), start=1):
        config = ApertureConfig(**{**raw.get("base", {}), **changes})
        dt, h, flow = simulate(config, rate)
        source = add_hiss(flow_derivative(flow, dt), flow, config)
        x = condition(resample(source, dt, audio), audio)
        write_wav(out / f"{k:02d}_{name}.wav", x, audio)
        result = {
            **measure(x, rate),
            "gas_volume_ml": float(flow.sum() * dt * 1e6),
            "level_db_at_1m": sound_level_db(x),
        }
        summary[name] = {"config": dataclasses.asdict(config), **result}
        sounds += [x / x.std(), gap]  # equal loudness, for comparison by ear
        panels.append((f"{k}. {name}", dt, h, x))
        print(
            f"{name:<18}{result['pulse_modulation']:7.2f}{result['periodicity']:7.2f}"
            f"{result['pitch_hz']:8.0f}{result['crest_factor']:7.1f}"
            f"{result['gas_volume_ml']:7.0f}{result['level_db_at_1m']:7.0f}"
        )

    write_wav(out / "all.wav", np.concatenate(sounds[:-1]), audio)
    meta = {"name": raw["name"], "commit": commit, "variants": summary}
    (out / "summary.json").write_text(json.dumps(meta, indent=2) + "\n")
    caption = f"{raw['name']}, commit {commit}: prescribed motion, quasi-steady flow"
    save_aperture_trial(out / "trial.png", panels, rate, caption)
    print(f"-> {out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
