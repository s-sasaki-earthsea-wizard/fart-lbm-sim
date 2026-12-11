"""Milestone 0: verify the container, the CUDA backend and the D2Q9 basics.

Checks, in order:
  1. Taichi really runs on CUDA (no silent CPU fallback).
  2. ffmpeg, libsndfile and headless matplotlib are usable.
  3. A periodic D2Q9 BGK standing sound wave travels at c_s = 1/sqrt(3).
  4. D2Q9 throughput, to estimate the run time of the real experiments.

Exits with a non-zero status if check 1, 2 or 3 fails.
"""

import ctypes.util
import io
import math
import shutil
import subprocess
import sys
import time

import numpy as np
import taichi as ti

from ti_runtime import init_taichi

C = ((0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1))
W = (4 / 9, *(1 / 9,) * 4, *(1 / 36,) * 4)
LATTICE_CS = 1.0 / math.sqrt(3.0)
SOUND_SPEED = 343.0  # m/s
MAX_CS_ERROR = 0.005


@ti.data_oriented
class PeriodicD2Q9:
    """Minimal periodic BGK solver storing deviations f_i - w_i.

    Storing deviations keeps small acoustic signals from being rounded off
    against the background density in single precision.
    """

    def __init__(self, nx: int, ny: int, tau: float, history: int = 1):
        self.nx, self.ny, self.omega = nx, ny, 1.0 / tau
        layout = ti.Layout.SOA
        self.a = ti.Vector.field(9, ti.f32, shape=(nx, ny), layout=layout)
        self.b = ti.Vector.field(9, ti.f32, shape=(nx, ny), layout=layout)
        self.history = ti.field(ti.f32, shape=history)

    @ti.kernel
    def init_wave(self, f: ti.template(), amplitude: ti.f32):
        for x, y in f:
            drho = amplitude * ti.cos(2.0 * math.pi * x / self.nx)
            for i in ti.static(range(9)):
                f[x, y][i] = W[i] * drho

    @ti.kernel
    def step(self, src: ti.template(), dst: ti.template()):
        for x, y in dst:
            g = ti.Vector.zero(ti.f32, 9)
            drho, mx, my = 0.0, 0.0, 0.0
            for i in ti.static(range(9)):
                xs = (x - C[i][0] + self.nx) % self.nx
                ys = (y - C[i][1] + self.ny) % self.ny
                g[i] = src[xs, ys][i]
                drho += g[i]
                mx += C[i][0] * g[i]
                my += C[i][1] * g[i]
            rho = 1.0 + drho
            ux, uy = mx / rho, my / rho
            usq = ux * ux + uy * uy
            for i in ti.static(range(9)):
                cu = C[i][0] * ux + C[i][1] * uy
                geq = W[i] * (drho + rho * (3.0 * cu + 4.5 * cu * cu - 1.5 * usq))
                dst[x, y][i] = g[i] + self.omega * (geq - g[i])

    @ti.kernel
    def record_wave(self, f: ti.template(), t: ti.i32):
        for x, y in f:
            phase = ti.cos(2.0 * math.pi * x / self.nx)
            self.history[t] += f[x, y].sum() * phase * 2.0 / (self.nx * self.ny)

    def run(self, steps: int, record: bool = False):
        for t in range(steps):
            if record:
                self.record_wave(self.a, t)
            self.step(self.a, self.b)
            self.a, self.b = self.b, self.a


def check_system() -> None:
    """Check the OS packages and headless rendering."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found")
    encoders = subprocess.run(
        ["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, check=True
    ).stdout
    if "libx264" not in encoders:
        raise RuntimeError("ffmpeg has no libx264 encoder")
    if ctypes.util.find_library("sndfile") is None:
        raise RuntimeError("libsndfile not found")

    import matplotlib
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot([0, 1])
    fig.savefig(io.BytesIO(), format="png")
    print(f"[OK] ffmpeg+libx264, libsndfile, matplotlib ({matplotlib.get_backend()})")


def check_sound_speed() -> None:
    """Measure the sound speed from the zero crossings of a standing wave."""
    nx = 256
    steps = int(nx / LATTICE_CS)  # one period
    sim = PeriodicD2Q9(nx, 8, tau=0.55, history=steps)
    sim.init_wave(sim.a, 1e-4)
    sim.run(steps, record=True)
    h = sim.history.to_numpy()
    idx = np.nonzero(np.diff(np.sign(h)))[0]
    if len(idx) != 2:
        raise RuntimeError(f"expected 2 zero crossings, found {len(idx)}")
    crossings = idx + h[idx] / (h[idx] - h[idx + 1])
    cs = nx / (2.0 * (crossings[1] - crossings[0]))
    error = cs / LATTICE_CS - 1.0
    status = "OK" if abs(error) < MAX_CS_ERROR else "NG"
    print(f"[{status}] sound speed: {cs:.5f} (theory {LATTICE_CS:.5f}, error {error:+.3%})")
    if status == "NG":
        raise RuntimeError("sound speed is out of tolerance")


def benchmark(nx: int, ny: int, dx_mm: float, steps: int = 20000) -> None:
    """Print throughput and the projected time for 0.5 s of physical time."""
    sim = PeriodicD2Q9(nx, ny, tau=0.55)
    sim.init_wave(sim.a, 1e-4)
    sim.run(200)  # compile and warm up both buffer orders
    ti.sync()
    start = time.perf_counter()
    sim.run(steps)
    ti.sync()
    per_step = (time.perf_counter() - start) / steps
    dt = dx_mm * 1e-3 * LATTICE_CS / SOUND_SPEED
    needed = 0.5 / dt
    print(
        f"  {nx:>5}x{ny:<5} dx={dx_mm:<5}mm  {nx * ny / per_step / 1e6:7.0f} MLUPS  "
        f"{per_step * 1e6:6.1f} us/step  0.5 s = {needed / 1e6:.2f}M steps "
        f"-> {needed * per_step / 60:.1f} min"
    )


def main() -> int:
    arch = init_taichi(require_gpu=True)
    print(f"[OK] Python {sys.version.split()[0]}, Taichi {ti.__version__}, backend: {arch}")
    check_system()
    check_sound_speed()
    print("D2Q9 BGK throughput (periodic box, no walls / FSI / sponge / output):")
    # Two populations take 72 bytes per cell. The first two grids fit in the 64 MB
    # L2 cache of an RTX 5080; the last one does not and is bound by VRAM bandwidth.
    benchmark(512, 384, 0.25)
    benchmark(1024, 768, 0.125)
    benchmark(1536, 1024, 0.125)
    return 0


if __name__ == "__main__":
    sys.exit(main())
