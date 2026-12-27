"""Milestone 2: verify the moving walls of the slit.

  1. Closed walls do not leak, whether parallel or tilted.
  2. Walls on the grid lines match the fixed slit.
  3. The flow varies smoothly while a wall crosses a cell.
  4. Walls that move without a pressure difference displace the volume that they sweep.

Exits with a non-zero status if a check fails.
"""

import sys

import numpy as np

from fsi_wall import WallMotion
from lbm_solver import C, JetConfig, JetSolver
from ti_runtime import init_taichi

DURATION_MS = 12.0
SAMPLE_INTERVAL = 200  # steps between samples of the flow in the chamber
MAX_LEAK = 1e-3  # relative to an opening of 1 mm
MAX_MISMATCH = 0.01
SMOOTH_RANGE = (0.35, 0.65)  # of the step between grid lines, for a half-covered cell
SWEEP_HZ, SWEEP_MM = 130.0, (2.0, 1.0)
MAX_LOST_VOLUME = 0.03


def chamber_flow(solver: JetSolver) -> float:
    """Return the flow through a section upstream of the slit, in lattice units."""
    section = solver.f[0].to_numpy()[solver.x0 - 8, 1:-1]
    return float((section @ np.array([c[0] for c in C], np.float32)).sum())


def mean_flow(opening_mm: float, moving: bool, tilt_mm: float = 0.0) -> tuple[float, float]:
    """Return the mean flow out of the slit and in the chamber over the second half of the run.

    The solver records no flow while the outlet is closed, so only the flow in the
    chamber tells whether closed walls leak.
    """

    def hold(dt, steps):
        t = np.arange(steps) * dt
        pressure = 2800.0 * (0.5 - 0.5 * np.cos(np.pi * np.minimum(t / 2e-3, 1.0)))
        return WallMotion(np.full(steps, opening_mm * 1e-3), pressure)

    init_taichi(log_level="error")
    config = JetConfig(slit_opening_mm=max(opening_mm, 1.0), wall_tilt_mm=tilt_mm)
    solver = JetSolver(config, DURATION_MS, hold if moving else None)
    solver.advance(solver.max_steps // 2)
    chamber = []
    while solver.steps_done < solver.max_steps:
        solver.advance(min(SAMPLE_INTERVAL, solver.max_steps - solver.steps_done))
        chamber.append(chamber_flow(solver))
    solver.check()
    flow = solver.signals()["flow"]
    to_physical = solver.velocity_scale * solver.dx
    return float(flow[len(flow) // 2 :].mean()), float(np.mean(chamber)) * to_physical


def displaced_volume(tilt_mm: float) -> float:
    """Return the volume of the displaced air relative to the volume that the walls sweep."""

    def sweep(dt, steps):
        part = 0.5 - 0.5 * np.cos(2.0 * np.pi * SWEEP_HZ * np.arange(steps) * dt)
        opening = SWEEP_MM[0] + (SWEEP_MM[1] - SWEEP_MM[0]) * part
        return WallMotion(opening * 1e-3, np.zeros(steps))

    init_taichi(log_level="error")
    solver = JetSolver(JetConfig(wall_tilt_mm=tilt_mm), 1e3 / SWEEP_HZ, sweep)
    chamber = []
    while solver.steps_done + SAMPLE_INTERVAL <= solver.max_steps:
        solver.advance(SAMPLE_INTERVAL)
        chamber.append(chamber_flow(solver))
    solver.check()
    ends = SAMPLE_INTERVAL * np.arange(1, len(chamber) + 1)
    taken_in = np.array(chamber) * solver.velocity_scale * solver.dx
    taken_in -= solver.signals()["flow"][ends - 1]
    opening = sweep(solver.dt, solver.max_steps).opening_m
    swept = np.gradient(opening, solver.dt)[ends - 1] * (solver.x1 - solver.x0) * solver.dx
    return float((taken_in @ swept) / (swept @ swept))


def report(ok: bool, text: str) -> bool:
    print(f"[{'OK' if ok else 'NG'}] {text}", flush=True)
    return ok


def main() -> int:
    fixed, _ = mean_flow(1.0, moving=False)
    results = []
    for name, tilt in (("parallel", 0.0), ("tilted", JetConfig().wall_tilt_mm)):
        leak = max(abs(q) for q in mean_flow(0.0, moving=True, tilt_mm=tilt)) / fixed
        text = f"closed {name} walls leak {leak:.1e} of the flow at 1 mm"
        results.append(report(leak < MAX_LEAK, text))

    narrow, _ = mean_flow(1.0, moving=True)
    mismatch = abs(narrow / fixed - 1.0)
    results.append(report(mismatch < MAX_MISMATCH, f"1 mm: {mismatch:.2%} off the fixed slit"))

    # Each wall moves by one cell between 1 mm and 1.25 mm.
    wide, _ = mean_flow(1.25, moving=True)
    half, _ = mean_flow(1.125, moving=True)
    position = (half - narrow) / (wide - narrow)
    ok = SMOOTH_RANGE[0] < position < SMOOTH_RANGE[1]
    results.append(report(ok, f"half-covered cell: {position:.2f} of the way to the next line"))

    for name, tilt in (("parallel", 0.0), ("tilted", JetConfig().wall_tilt_mm)):
        ratio = displaced_volume(tilt)
        text = f"moving {name} walls displace {ratio:.3f} of the volume that they sweep"
        results.append(report(abs(ratio - 1.0) <= MAX_LOST_VOLUME, text))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
