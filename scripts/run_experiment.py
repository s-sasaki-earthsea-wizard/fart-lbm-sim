"""Run a jet experiment and write its audio, spectrogram and video.

Usage: python3 scripts/run_experiment.py configs/m1_fixed_slit.yaml
"""

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import taichi as ti
import yaml

from audio_synth import AudioConfig, condition, flow_derivative, resample, write_wav
from lbm_solver import DivergedError, JetConfig, JetSolver
from ti_runtime import init_taichi
from visualizer import VideoConfig, VideoWriter, save_spectrogram

CHECK_INTERVAL = 2000  # steps between divergence checks; each one reads from the GPU
SECTIONS = {"name", "duration_ms", "jet", "audio", "video"}


def load_config(path: Path) -> dict:
    """Read a YAML file, rejecting unknown sections."""
    raw = yaml.safe_load(path.read_text())
    unknown = set(raw) - SECTIONS
    if unknown:
        raise ValueError(f"unknown sections in {path}: {sorted(unknown)}")
    return {
        "name": raw.get("name", path.stem),
        "duration_ms": float(raw["duration_ms"]),
        "jet": JetConfig(**raw.get("jet", {})),
        "audio": AudioConfig(**raw.get("audio", {})),
        "video": VideoConfig(**raw.get("video", {})),
    }


def simulate(solver: JetSolver, total: int, video_config: VideoConfig | None, path: Path) -> float:
    """Run the solver, drawing the video on the way.

    Returns:
        The peak Mach number.
    """
    frames = []
    if video_config is not None:
        v = video_config
        count = int((v.end_ms - v.start_ms) / v.interval_ms + 1e-9) + 1
        steps = [solver.steps_for(v.start_ms + k * v.interval_ms) for k in range(count)]
        frames = [s for s in steps if s <= total]
    video = VideoWriter(path, solver, video_config) if frames else None
    peak, started, report = 0.0, time.perf_counter(), 0.1
    try:
        while True:
            if frames and frames[0] == solver.steps_done:
                video.add(solver)
                frames.pop(0)
                continue
            if solver.steps_done % CHECK_INTERVAL == 0 or solver.steps_done == total:
                peak = max(peak, solver.check())
            if solver.steps_done == total:
                break
            next_check = (solver.steps_done // CHECK_INTERVAL + 1) * CHECK_INTERVAL
            target = min([total, next_check, *frames[:1]])
            solver.advance(target - solver.steps_done)
            if solver.steps_done >= report * total:
                elapsed = time.perf_counter() - started
                print(f"  {solver.time_ms:7.1f} ms  ({elapsed:.0f} s elapsed)", flush=True)
                report += 0.1
    finally:
        if video is not None:
            video.close()
    return peak


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path, help="default: outputs/<name>")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    audio: AudioConfig = config["audio"]
    out = args.output or Path("outputs") / config["name"]
    out.mkdir(parents=True, exist_ok=True)
    commit = os.environ.get("GIT_COMMIT") or "unknown"

    arch = init_taichi()
    solver = JetSolver(config["jet"], config["duration_ms"])
    info = solver.describe()
    total = solver.max_steps
    print(
        f"{config['name']}: {solver.nx}x{solver.ny} cells, {total} steps on {arch}, "
        f"Re = {info['reynolds']:.0f}, viscosity = {info['viscosity_ratio_to_air']:.1f} x air"
    )

    started = time.perf_counter()
    try:
        video_config = None if args.no_video else config["video"]
        peak_mach = simulate(solver, total, video_config, out / "jet.mp4")
    except DivergedError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    elapsed = time.perf_counter() - started

    signals = solver.signals()
    np.savez(
        out / "signals.npz",
        dt=solver.dt,
        flow=signals["flow"].astype(np.float32),
        mics=signals["mics"].astype(np.float32),
    )

    # Physical signals at the audio rate: the microphones, then the flow.
    sources = []
    for k, mic in enumerate(signals["mics"]):
        x, y = config["jet"].mics_mm[k]
        name = f"mic{k}" if len(signals["mics"]) > 1 else "mic"
        title = f"Microphone pressure ({x:g} mm along, {y:g} mm off the axis)"
        sources.append((name, title, "Pressure (Pa)", mic))
    derivative = flow_derivative(signals["flow"], solver.dt)
    sources.append(("dqdt", "Flow derivative dQ/dt, per unit depth", "dQ/dt (m²/s²)", derivative))

    full_scale, panels = {}, []
    for name, title, unit, raw in sources:
        samples = condition(resample(raw, solver.dt, audio), audio)
        full_scale[name] = write_wav(out / f"{name}.wav", samples, audio)
        panels.append((title, unit, samples))
    jet = config["jet"]
    caption = (
        f"{config['name']}, commit {commit}: opening {jet.slit_opening_mm:g} mm, "
        f"{jet.pressure_pa:g} Pa, TRT, tau = {jet.tau:g}, dx = {jet.dx_mm:g} mm"
    )
    save_spectrogram(
        out / "spectrogram.png", panels, audio.sample_rate, audio.skip_ms * 1e-3, caption
    )

    half = total // 2
    bernoulli_flow = solver.bernoulli_speed * solver.opening * solver.dx
    discharge = float(signals["flow"][half:].mean() / bernoulli_flow)
    meta = {
        "name": config["name"],
        "commit": commit,
        "backend": arch,
        "taichi": ".".join(map(str, ti.__version__)),
        "duration_ms": config["duration_ms"],
        "steps": total,
        "wall_time_s": round(elapsed, 1),
        "jet": info,
        "audio": dataclasses.asdict(audio),
        "wav_full_scale": full_scale,
        "peak_mach": peak_mach,
        "discharge_coefficient": discharge,
        "mic_rms_pa": [float(m[half:].std()) for m in signals["mics"]],
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Cd = {discharge:.3f}, peak Mach = {peak_mach:.3f}, {elapsed:.0f} s -> {out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
