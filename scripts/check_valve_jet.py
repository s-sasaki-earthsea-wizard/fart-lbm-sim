"""Milestone 3b: compare the force law of the 0-D valve with the flow solver.

The checks and their limits were set in issue #12 before the flow solver was run, except
N4, which was added after N2 had revealed that the walls swallowed the air they displaced.

  N1. Two ways to measure the pressure on parallel faces agree.
  N2. The work per cycle does not depend on the grid.
  N3. The work per cycle repeats.
  N4. Lips that move without a pressure difference displace the volume that they sweep.
  S1. The flow and the pressures of lips at rest match the 0-D model.
  S2. The work per cycle and the flow of moving lips match the 0-D model.
  S3. Lips that move freely start to vibrate at the pressure of the 0-D model.

Usage::

    python3 scripts/check_valve_jet.py motions      # first; writes the motions for S2
    python3 scripts/check_valve_jet.py run CASE...  # still_1_0.5, move_A_1, free_2300, sweep
    python3 scripts/check_valve_jet.py judge        # last; exits with 1 if a check fails

Cases are independent, so several can run at the same time. ``--dx`` sets the grid.
"""

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from lbm_solver import AIR_VISCOSITY, DivergedError, JetConfig
from ti_runtime import init_taichi, init_taichi_cpu
from unsteady_law import unsteady_response
from valve_jet import CoupledJet, LipMotion, LipShape, ValveJet
from valve_model import ValveBatch, ValveConfig, steady_response

COARSE = 0.125  # mm
VISCOSITY_RATIO = 16.5
PRESSURE = 2800.0  # Pa
VALVE = {
    "closing_pressure_pa": -600.0,
    "frequency_hz": 100.0,
    "hold_volume": 1.0,
    "viscosity_ratio": VISCOSITY_RATIO,
}
GAPS = (0.5, 1.0, 2.0)  # mm
STILL_MS, RAMP_MS = 12.0, 2.0
SKIPPED, AVERAGED = 3, 12  # cycles of moving lips; single cycles differ by 4%
REPEATS = (1, 2, 3)  # runs that differ only in the tiny disturbance at the start
FREE_RAMP_MS, RELEASE_MS, KICK_MM = 5.0, 15.0, 0.1
FREE_MS = {1700: 120.0, 2300: 120.0, 2800: 300.0}
SWEEP_HZ = 132.0
BLOCK_S = 1.6e-6  # signals are averaged over this time before they are saved
CHECK_INTERVAL = 5000  # steps

LIMIT_FACES, LIMIT_GRID, LIMIT_REPEAT, LIMIT_VOLUME = 0.03, 0.03, 0.03, 0.03
LIMIT_FLOW, LIMIT_PRESSURE = 0.10, 0.05
LIMIT_WORK, LIMIT_WAVEFORM = 0.10, 0.05
LIMIT_PITCH = 0.05


def jet_config(dx: float) -> JetConfig:
    """Return the setup of milestone 1 on another grid, with the same physical properties."""
    base, ratio = JetConfig(), dx / COARSE
    return JetConfig(
        dx_mm=dx,
        tau=0.5 + (base.tau - 0.5) / ratio,
        sponge_strength=base.sponge_strength * ratio,
        drag_strength=base.drag_strength * ratio,
        viscous_sponge_tau=base.viscous_sponge_tau / ratio,
    )


def ramp(t: np.ndarray) -> np.ndarray:
    return PRESSURE * (0.5 - 0.5 * np.cos(np.pi * np.minimum(t / (RAMP_MS * 1e-3), 1.0)))


def crossings(x: np.ndarray, dt: float) -> np.ndarray:
    """Return the times at which a signal rises through the middle of its range."""
    y = x - 0.5 * (x.max() + x.min())
    k = np.nonzero((y[1:] > 0.0) & (y[:-1] <= 0.0))[0]
    return (k - y[k] / (y[k + 1] - y[k])) * dt


def make_motions(out: Path) -> None:
    """Take one period of the vibrating 0-D valve as the motion for S2.

    Motion A, which stays open, comes from the viscosity of the flow solver, and motion B,
    which closes, from that of air.
    """
    init_taichi_cpu(4)
    configs = [ValveConfig(**{**VALVE, "viscosity_ratio": v}) for v in (VISCOSITY_RATIO, 1.0)]
    batch = ValveBatch(configs, 1.0 / 384000.0, 64)
    batch.run(0.9)
    batch.every = 4
    signals = batch.run(0.1, np.ones(9601))
    result = {}
    for n, name in enumerate("AB"):
        gaps = [signals["gap1"][n], signals["gap2"][n]]
        times = crossings(gaps[1], signals["dt"])
        period = (times[-1] - times[0]) / (len(times) - 1)
        spread = np.ptp(np.diff(times)) / period
        t = np.arange(len(gaps[0])) * signals["dt"]
        phase = np.linspace(0.0, 1.0, 1025)
        curves = [np.interp(times[-2] + phase * period, t, g) for g in gaps]
        for curve in curves:
            curve[-1] = curve[0]
        result[f"{name}_period"], result[f"{name}_gaps"] = period, np.array(curves)
        text = ", ".join(f"{c.min() * 1e3:.2f} to {c.max() * 1e3:.2f} mm" for c in curves)
        print(f"motion {name}: {1.0 / period:.1f} Hz, gaps {text}, periods within {spread:.1e}")
    np.savez(out / "motions.npz", **result)


def periodic_motion(out: Path, name: str):
    """Return the period and the function that samples a motion at the steps of the solver."""
    saved = np.load(out / "motions.npz")
    period, gaps = float(saved[f"{name}_period"]), saved[f"{name}_gaps"]
    phase = np.linspace(0.0, 1.0, gaps.shape[1])
    curves = [CubicSpline(phase, g, bc_type="periodic") for g in gaps]

    def motion(dt: float, steps: int) -> LipMotion:
        t = np.arange(steps) * dt
        return LipMotion(*(curve(t / period % 1.0) for curve in curves), ramp(t))

    return period, motion


def still_motion(gap1: float, gap2: float):
    def motion(dt: float, steps: int) -> LipMotion:
        gaps = (np.full(steps, g * 1e-3) for g in (gap1, gap2))
        return LipMotion(*gaps, ramp(np.arange(steps) * dt))

    return motion


def sweep_motion(dt: float, steps: int) -> LipMotion:
    """Close and open both edges once, by different amounts, without a pressure difference."""
    part = 0.5 - 0.5 * np.cos(2.0 * np.pi * SWEEP_HZ * np.arange(steps) * dt)
    return LipMotion((2.2 - 0.5 * part) * 1e-3, (1.6 - part) * 1e-3, np.zeros(steps))


def equilibrium(config: ValveConfig) -> np.ndarray:
    """Return the state in which the lips and the pocket of the 0-D valve come to rest."""
    values = {**vars(config), "damping_ratio": 3.0}
    batch = ValveBatch([ValveConfig(**values)], 1.0 / 384000.0, 64)
    batch.run(1.0)
    state = batch.state.to_numpy()[0]
    state[[1, 3]] = 0.0
    return state


def run_case(out: Path, case: str, dx: float) -> None:
    """Run the flow solver for one case and save its signals."""
    kind, *values = case.split("_")
    extra = {}
    if kind == "free":
        init_taichi_cpu(2)
        pressure = float(values[0])
        valve = ValveConfig(**VALVE, pressure_pa=pressure, ramp_ms=FREE_RAMP_MS)
        start = equilibrium(valve)
        start[[0, 2]] += 0.5 * KICK_MM * 1e-3
        start[4:6] = 0.0  # the pocket fills while the lips are held
    seed = int(values[1]) if kind == "move" else 0
    init_taichi(require_gpu=True, log_level="error", random_seed=seed)
    config = jet_config(dx)
    if kind in ("still", "step"):
        lips = LipShape(mouth="step" if kind == "step" else "slope")
        jet = ValveJet(config, STILL_MS, lips, still_motion(*(float(v) for v in values)))
    elif kind == "sweep":
        jet = ValveJet(config, 1e3 / SWEEP_HZ, LipShape(), sweep_motion)
    elif kind == "move":
        period, motion = periodic_motion(out, values[0])
        jet = ValveJet(config, (SKIPPED + AVERAGED) * period * 1e3, LipShape(), motion)
        extra["period"] = period
    elif kind == "free":
        jet = CoupledJet(config, FREE_MS[int(pressure)], LipShape(), valve, start, RELEASE_MS)
    else:
        raise ValueError(f"unknown case {case}")

    started, peak = time.perf_counter(), 0.0
    diverged = False
    while jet.steps_done < jet.max_steps and not diverged:
        jet.advance(min(CHECK_INTERVAL, jet.max_steps - jet.steps_done))
        try:
            peak = max(peak, jet.check())
        except DivergedError as error:
            print(f"{case} at {dx} mm: {error}")
            diverged = True
    signals = jet.signals()
    signals.pop("mics")
    if kind != "free":
        path = jet.path[:, : jet.steps_done]
        signals["gap1"], signals["gap2"] = 2.0 * path[[0, 2]] * jet.dx
        signals["speed1"], signals["speed2"] = path[[1, 3]] * jet.dx / jet.dt
    block = max(1, round(BLOCK_S / jet.dt))
    blocks = jet.steps_done // block
    data = {
        name: x[: blocks * block].reshape(blocks, block, *x.shape[1:]).mean(1)
        for name, x in signals.items()
    }
    elapsed = time.perf_counter() - started
    commit = os.environ.get("GIT_COMMIT") or "unknown"
    np.savez_compressed(
        out / f"{case}_{dx}.npz",
        **data,
        **extra,
        dt=block * jet.dt,
        diverged=diverged,
        viscosity_ratio=jet.viscosity / AIR_VISCOSITY,
        commit=commit,
    )
    print(f"{case} at {dx} mm: {jet.steps_done} steps in {elapsed:.0f} s, peak Mach {peak:.2f}")


def load(out: Path, case: str, dx: float) -> dict | None:
    path = out / f"{case}_{dx}.npz"
    return dict(np.load(path)) if path.exists() else None


def lip_lengths() -> np.ndarray:
    shape = LipShape()
    return np.array([shape.funnel_mm, shape.edge1_mm, shape.edge2_mm]) * 1e-3


def cycle_work(data: dict, force1: np.ndarray, force2: np.ndarray) -> np.ndarray:
    """Return the work of the air on one lip in each cycle, in J per m of breadth."""
    power = force1 * data["speed1"] + force2 * data["speed2"]
    total = np.concatenate([[0.0], np.cumsum(power) * float(data["dt"])])
    t = np.arange(len(total)) * float(data["dt"])
    ends = np.minimum(np.arange(SKIPPED + AVERAGED + 1) * float(data["period"]), t[-1])
    return np.diff(np.interp(ends, t, total))


def solver_work(data: dict) -> np.ndarray:
    force = data["force"].mean(1)
    return cycle_work(data, force[:, 0] + force[:, 1], force[:, 2])


class Report:
    """Prints the checks and collects their numbers."""

    def __init__(self):
        self.rows, self.failed = {}, []

    def check(self, name: str, ok: bool, text: str, **numbers) -> None:
        print(f"[{'OK' if ok else 'NG'}] {name} {text}", flush=True)
        self.rows[name] = {"ok": bool(ok), "text": text, **numbers}
        if not ok:
            self.failed.append(name)

    def note(self, name: str, text: str, **numbers) -> None:
        print(f"     {name} {text}", flush=True)
        self.rows[name] = {"text": text, **numbers}


def breadth() -> float:
    return ValveConfig().breadth_mm * 1e-3


def law(data: dict) -> dict:
    """Apply the 0-D law to the gaps and the upstream pressure of a run, per m of breadth."""
    config = ValveConfig(viscosity_ratio=float(data["viscosity_ratio"]))
    result = steady_response(config, data["gap1"], data["gap2"], data["upstream"])
    return {**result, "flow": result["flow"] / breadth()}


def judge_still(out: Path, dx: float, mouth: str, report: Report) -> None:
    """Check N1 and S1; a right-angled mouth is only reported."""
    faces, lengths = [], lip_lengths()
    for gap1, gap2 in itertools.product(GAPS, GAPS):
        case = f"{mouth}_{gap1:g}_{gap2:g}"
        data = load(out, case, dx)
        if data is None:
            continue
        half = slice(len(data["flow"]) // 2, None)
        mean = {k: data[k][half].mean(0) for k in ("flow", "upstream", "face", "near")}
        lips = mean["face"] / lengths
        reference = {k: v[half].mean() for k, v in law(data).items()}
        flow = mean["flow"] / reference["flow"] - 1.0
        pressures = lips.mean(0)
        off = (pressures[1:] - [reference["p1"], reference["p2"]]) / mean["upstream"]
        text = (
            f"gaps {gap1:g} and {gap2:g} mm: flow {flow:+.1%}, "
            f"pressure on the edges {off[0]:+.1%} and {off[1]:+.1%} of the upstream one"
        )
        numbers = {
            "flow": float(mean["flow"]),
            "flow_law": float(reference["flow"]),
            "pressures": pressures.tolist(),
            "pressures_law": [float(reference["p1"]), float(reference["p2"])],
            "lips": lips.tolist(),
            "upstream": float(mean["upstream"]),
        }
        name = f"{'S1' if mouth == 'still' else 'right-angled mouth'} {case}"
        if mouth == "still":
            ok = abs(flow) <= LIMIT_FLOW and np.abs(off).max() <= LIMIT_PRESSURE
            report.check(name, ok, text, **numbers)
            if gap1 == gap2:
                faces.append(np.abs(mean["face"] / mean["near"] - 1.0)[:, 1:].max())
        else:
            report.note(name, text, **numbers)
    if faces:
        worst = float(max(faces))
        text = f"two measures of the pressure on parallel faces: {worst:.1%} apart"
        report.check("N1", worst <= LIMIT_FACES, text, value=worst)


def judge_volume(out: Path, dx: float, report: Report) -> None:
    """Check N4."""
    data = load(out, "sweep", dx)
    if data is None:
        return
    lengths = lip_lengths()
    swept = 2.0 * ((lengths[0] + lengths[1]) * data["speed1"] + lengths[2] * data["speed2"])
    ratio = float((data["inflow"] - data["flow"]) @ swept / (swept @ swept))
    text = f"moving lips displace {ratio:.3f} of the volume that they sweep"
    report.check("N4", abs(ratio - 1.0) <= LIMIT_VOLUME, text, value=ratio)


def repeats(out: Path, name: str, dx: float) -> list[dict]:
    runs = [load(out, f"move_{name}_{k}", dx) for k in REPEATS]
    return [r for r in runs if r is not None]


def mean_work(data: dict) -> float:
    """Return the work of the solver per cycle and per lip in J."""
    return float(solver_work(data)[SKIPPED:].mean()) * breadth()


def judge_grid(out: Path, dx: float, report: Report) -> None:
    """Check N2 and N3."""
    for name in "AB":
        works = [mean_work(r) for r in repeats(out, name, dx)]
        if len(works) < len(REPEATS):
            continue
        spread = float(np.ptp(works) / abs(np.mean(works)))
        text = f"work of motion {name} in {len(works)} runs: {spread:.1%} apart"
        report.check(f"N3 {name}", spread <= LIMIT_REPEAT, text, works=works)
        finer = [mean_work(r) for r in repeats(out, name, dx / 2.0)]
        if finer:
            change = float(np.mean(finer) / np.mean(works) - 1.0)
            text = f"work of motion {name} on half the grid spacing: {change:+.1%}"
            if name == "A":
                report.check("N2", abs(change) <= LIMIT_GRID, text, works=finer)
            else:
                report.note("N2 motion B", text, works=finer)


def judge_moving(out: Path, dx: float, report: Report) -> None:
    """Check S2, with the unsteady terms if the steady law misses the work.

    Motion B is only reported: the pressure between flat faces that part from contact
    depends on gaps far below a cell, and on the roughness of the faces (issue #12).
    """
    for name in "AB":
        runs = repeats(out, name, dx)
        if len(runs) < len(REPEATS):
            continue
        ok = compare_law(name, runs, law, "steady law", report)
        if name == "A" and not ok:
            compare_law(name, runs, extended_law, "law with inertia and displaced air", report)


def extended_law(data: dict) -> dict:
    """Apply the law with the inertia of the air and the air that the lips displace."""
    config = ValveConfig(viscosity_ratio=float(data["viscosity_ratio"]))
    given = (data[k] for k in ("gap1", "gap2", "upstream"))
    result = unsteady_response(config, *given, float(data["dt"]))
    return {**result, "flow": result["flow"] / breadth()}


def compare_law(name: str, runs: list[dict], rule, title: str, report: Report) -> bool:
    """Compare the work and the flow of the solver with a law; return whether the work fits."""
    lengths = lip_lengths()
    works, laws, waves = [], [], []
    for data in runs:
        given = rule(data)
        force1 = lengths[0] * data["upstream"] + lengths[1] * given["p1"]
        work = cycle_work(data, force1, lengths[2] * given["p2"])[SKIPPED:].mean()
        works.append(mean_work(data))
        laws.append(float(work) * breadth())
        late = slice(round(SKIPPED * float(data["period"]) / float(data["dt"])), None)
        error = (data["flow"] - given["flow"])[late]
        waves.append(np.sqrt((error**2).mean() / (given["flow"][late] ** 2).mean()))
    off, wave = float(np.mean(works) / np.mean(laws) - 1.0), float(np.mean(waves))
    size = f"{np.mean(works) * 1e6:.1f} uJ, {title} {np.mean(laws) * 1e6:.1f} uJ"
    text = f"motion {name}: work {size} ({off:+.1%})"
    ok = abs(off) <= LIMIT_WORK
    flow = f"motion {name}: flow differs from the {title} by {wave:.1%} (rms)"
    if name == "A":
        report.check(f"S2 work {name}, {title}", ok, text, works=works, laws=laws)
        report.check(f"S2 flow {name}, {title}", wave <= LIMIT_WAVEFORM, flow, value=wave)
    else:
        report.note(f"S2 work {name}, cannot be judged", text, works=works, laws=laws)
        report.note(f"S2 flow {name}, cannot be judged", flow, value=wave)
    return ok


def growth_rate(gap: np.ndarray, dt: float, start: float, stop: float) -> float:
    """Return the growth rate in 1/s of a vibration between two times.

    The size of the strongest component is followed with a sliding window of three periods,
    so that noise and a slow drift do not count as a vibration.
    """
    window = gap[round(start / dt) : round(stop / dt)]
    window = window - window.mean()
    padded = 8 * len(window)
    spectrum = np.abs(np.fft.rfft(window * np.hanning(len(window)), padded))
    frequencies = np.fft.rfftfreq(padded, dt)
    band = (frequencies > 60.0) & (frequencies < 300.0)
    pitch = frequencies[band][spectrum[band].argmax()]
    n = round(3.0 / pitch / dt)
    taper = np.hanning(n)
    starts = np.arange(0, len(window) - n, n // 6)
    phase = np.exp(-2j * np.pi * pitch * np.arange(n) * dt)
    size = [abs((taper * phase * detrended(window[k : k + n])).sum()) for k in starts]
    return float(np.polyfit(starts * dt, np.log(size), 1)[0])


def detrended(x: np.ndarray) -> np.ndarray:
    t = np.linspace(-1.0, 1.0, len(x))
    return x - x.mean() - t * (t * x).sum() / (t * t).sum()


def free_vibration(data: dict) -> tuple[float, float, bool]:
    """Return the growth rate, the pitch in Hz until the lips touch, and whether they stick."""
    dt, gap = float(data["dt"]), data["gap2"]
    touches = np.nonzero(gap <= 0.0)[0]
    stop = (touches[0] if len(touches) else len(gap)) * dt
    start = (RELEASE_MS + 10.0) * 1e-3
    times = crossings(gap[round(start / dt) : round(stop / dt)], dt)
    pitch = (len(times) - 1) / (times[-1] - times[0])
    sticks = bool(gap[-round(0.01 / dt) :].max() < 0.05e-3)
    return growth_rate(gap, dt, start, stop), float(pitch), sticks


def judge_free(out: Path, dx: float, report: Report) -> None:
    """Check S3."""
    results = {}
    for pressure, sign in ((1700, -1), (2300, 1), (2800, 1)):
        data = load(out, f"free_{pressure}", dx)
        if data is None:
            continue
        rate, pitch, sticks = results[pressure] = free_vibration(data)
        end = "; the lips stick together" if sticks else ""
        text = (
            f"a small vibration at {pressure / 1e3} kPa: rate {rate:+.1f} 1/s, {pitch:.1f} Hz{end}"
        )
        numbers = {"rate": rate, "pitch": pitch, "sticks": sticks}
        if pressure == 2800:
            report.note(f"S3 {pressure}", text, **numbers)
        else:
            report.check(f"S3 {pressure}", rate * sign > 0.0, text, **numbers)
    if 2800 in results:
        batch = ValveBatch([ValveConfig(**VALVE)], 1.0 / 384000.0, 64)
        batch.run(0.9)
        batch.every = 4
        signals = batch.run(0.1, np.ones(9601))
        times = crossings(signals["gap2"][0], signals["dt"])
        expected = float((len(times) - 1) / (times[-1] - times[0]))
        _, pitch, sticks = results[2800]
        off = pitch / expected - 1.0
        text = f"pitch at 2.8 kPa: {pitch:.1f} Hz, law {expected:.1f} Hz ({off:+.1%})"
        text += "; not a steady vibration" if sticks else ""
        ok = abs(off) <= LIMIT_PITCH and not sticks
        report.check("S3 pitch", ok, text, pitch=pitch, law=expected)


def judge(out: Path, dx: float) -> bool:
    """Print all checks for which there are runs, and save them."""
    init_taichi_cpu(4)
    report = Report()
    judge_still(out, dx, "still", report)
    judge_grid(out, dx, report)
    judge_volume(out, dx, report)
    judge_moving(out, dx, report)
    judge_free(out, dx, report)
    judge_still(out, dx, "step", report)
    (out / f"report_{dx}.json").write_text(json.dumps(report.rows, indent=2) + "\n")
    return not report.failed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("motions", "run", "judge"))
    parser.add_argument("cases", nargs="*")
    parser.add_argument("--dx", type=float, default=COARSE)
    parser.add_argument("--output", type=Path, default=Path("outputs/m3b"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.action == "motions":
        make_motions(args.output)
    elif args.action == "run":
        for case in args.cases:
            run_case(args.output, case, args.dx)
    else:
        return 0 if judge(args.output, args.dx) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
