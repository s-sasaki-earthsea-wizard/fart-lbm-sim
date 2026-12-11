"""Milestone 1: verify the slit flow and the audio conversion.

  1. The flow through slits of three widths matches the friction theory.
  2. An audible tone keeps its frequency and amplitude, and an ultrasonic tone
     is removed instead of folding into the audible band.

Exits with a non-zero status if a check fails.
"""

import math
import sys

import numpy as np

from audio_synth import AudioConfig, resample
from lbm_solver import AIR_DENSITY, LATTICE_CS, SOUND_SPEED, JetConfig, JetSolver
from ti_runtime import init_taichi

MAX_CD_ERROR = 0.03
ENTRY_LOSS = 0.5  # assumed, as in ADR-0001


def theoretical_discharge(config: JetConfig, viscosity: float) -> float:
    """Solve dp = (1 + K) rho U^2 / 2 + 12 mu L U / h^2, relative to Bernoulli."""
    a = 0.5 * AIR_DENSITY * (1.0 + ENTRY_LOSS)
    b = 12.0 * AIR_DENSITY * viscosity * config.slit_length_mm / config.slit_opening_mm**2 * 1e3
    speed = (-b + math.sqrt(b * b + 4.0 * a * config.pressure_pa)) / (2.0 * a)
    return speed / math.sqrt(2.0 * config.pressure_pa / AIR_DENSITY)


def check_discharge(opening_mm: float) -> bool:
    """Compare the mean flow over 15-30 ms with the theory."""
    init_taichi(log_level="error")
    solver = JetSolver(JetConfig(slit_opening_mm=opening_mm), duration_ms=30.0)
    while solver.steps_done < solver.max_steps:
        solver.advance(min(2000, solver.max_steps - solver.steps_done))
        solver.check()
    flow = solver.signals()["flow"]
    ideal = solver.bernoulli_speed * opening_mm * 1e-3
    measured = flow[len(flow) // 2 :].mean() / ideal
    theory = theoretical_discharge(solver.config, solver.viscosity)
    ok = abs(measured - theory) < MAX_CD_ERROR
    status = "OK" if ok else "NG"
    print(f"[{status}] Cd at {opening_mm} mm: {measured:.3f} (theory {theory:.3f})", flush=True)
    return ok


def check_audio() -> bool:
    """Resample an audible and an ultrasonic tone from the lattice rate."""
    config = AudioConfig()
    dt = JetConfig().dx_mm * 1e-3 * LATTICE_CS / SOUND_SPEED
    t = np.arange(round(0.2 / dt)) * dt
    tone = resample(np.sin(2.0 * np.pi * 1000.0 * t), dt, config)
    # 30 kHz would fold to 18 kHz in the second stage, and 397 kHz to 1 kHz in the first
    # one, which thins the signal out to 396 kHz.
    ultrasound = resample(
        np.sin(2.0 * np.pi * 30e3 * t) + np.sin(2.0 * np.pi * 397e3 * t), dt, config
    )
    middle = slice(len(tone) // 4, 3 * len(tone) // 4)
    expected = np.sin(2.0 * np.pi * 1000.0 * np.arange(len(tone)) / config.sample_rate)
    error = np.abs(tone - expected)[middle].max()
    leak = np.abs(ultrasound)[middle].max()
    ok = error < 1e-3 and leak < 1e-3
    print(f"[{'OK' if ok else 'NG'}] audio: 1 kHz error {error:.1e}, ultrasound leak {leak:.1e}")
    return ok


def main() -> int:
    results = [check_audio()]
    results += [check_discharge(h) for h in (2.0, 1.0, 0.5)]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
