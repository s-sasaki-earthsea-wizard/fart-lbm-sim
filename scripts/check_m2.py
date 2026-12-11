"""Milestone 2: verify the moving walls of the slit while they stand still.

  1. Closed walls do not leak.
  2. Walls on the grid lines match the fixed slit.
  3. The flow varies smoothly while a wall crosses a cell.

Exits with a non-zero status if a check fails.
"""

import sys

import numpy as np

from fsi_wall import WallMotion
from lbm_solver import JetConfig, JetSolver
from ti_runtime import init_taichi

DURATION_MS = 12.0
MAX_LEAK = 1e-3  # relative to an opening of 1 mm
MAX_MISMATCH = 0.01
SMOOTH_RANGE = (0.35, 0.65)  # of the step between grid lines, for a half-covered cell


def mean_flow(opening_mm: float, moving: bool) -> float:
    """Return the mean flow over the second half of the run."""

    def hold(dt, steps):
        t = np.arange(steps) * dt
        pressure = 2800.0 * (0.5 - 0.5 * np.cos(np.pi * np.minimum(t / 2e-3, 1.0)))
        return WallMotion(np.full(steps, opening_mm * 1e-3), pressure)

    init_taichi(log_level="error")
    config = JetConfig(slit_opening_mm=max(opening_mm, 1.0), wall_tilt_mm=0.0)
    solver = JetSolver(config, DURATION_MS, hold if moving else None)
    solver.advance(solver.max_steps)
    solver.check()
    flow = solver.signals()["flow"]
    return float(flow[len(flow) // 2 :].mean())


def report(ok: bool, text: str) -> bool:
    print(f"[{'OK' if ok else 'NG'}] {text}", flush=True)
    return ok


def main() -> int:
    fixed = mean_flow(1.0, moving=False)
    results = []
    leak = abs(mean_flow(0.0, moving=True)) / fixed
    results.append(report(leak < MAX_LEAK, f"closed slit leaks {leak:.1e} of the flow at 1 mm"))

    narrow = mean_flow(1.0, moving=True)
    mismatch = abs(narrow / fixed - 1.0)
    results.append(report(mismatch < MAX_MISMATCH, f"1 mm: {mismatch:.2%} off the fixed slit"))

    # Each wall moves by one cell between 1 mm and 1.25 mm.
    wide, half = mean_flow(1.25, moving=True), mean_flow(1.125, moving=True)
    position = (half - narrow) / (wide - narrow)
    ok = SMOOTH_RANGE[0] < position < SMOOTH_RANGE[1]
    results.append(report(ok, f"half-covered cell: {position:.2f} of the way to the next line"))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
