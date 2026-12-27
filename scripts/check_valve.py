"""Milestone 3a: verify the self-oscillating valve (CPU only).

The checks and their limits were set in issue #10 before the model was run.

  V1. The damping at which one mass starts to vibrate matches a linear theory.
  V2. The flow through lips at rest matches the model of milestone 2.
  V3. In a steady vibration the work of the air equals the losses.
  V4. The result does not depend on the time step.
  V5. One mass does not vibrate if the pressure behind it is constant.
  V6. The gas that comes out is the gas that left the pocket.

Exits with a non-zero status if a check fails.
"""

import dataclasses
import itertools
import math
import sys

import numpy as np
from scipy.optimize import brentq, fsolve

from aperture_model import AIR_DENSITY, AIR_VISCOSITY, ENTRY_LOSS, ApertureConfig, steady_flow
from ti_runtime import init_taichi_cpu
from valve_model import STIFFNESS, ValveBatch, ValveConfig

DT = 1.0 / 384000.0
ONE_MASS = {"coupling": 1000.0}  # the edges then move as one
CONSTANT_PRESSURE = {"pocket_ml": 1e6, "hold_volume": 1.0, "feed_inertance": 1e-3}
CONSTANT_FLOW = {"feed_inertance": 1e4, "feed_resistance": 1e8, "hold_volume": 1.0}


def report(ok: bool, text: str) -> bool:
    print(f"[{'OK' if ok else 'NG'}] {text}", flush=True)
    return bool(ok)


class OneMass:
    """Linear theory of a single mass on a pocket of gas, derived by hand.

    With h = rest + 2 x for the whole lip, small changes of the flow Q(h, p) and of the
    force F(h, p) on one lip give, for a motion exp(s t)::

        m s^2 + r s + k - 2 F_h + 2 F_p Q_h / (s V / (rho c^2) + 1 / (I s + R) + Q_p) = 0
    """

    def __init__(self, config: ValveConfig):
        c = self.c = config.derived()
        self.m, self.k = c["m1"] + c["m2"], c["k1"] + c["k2"]
        self.omega = 2.0 * math.pi * config.frequency_hz
        gap = brentq(self.imbalance, max(1e-6, c["rest"] + 1e-9), 20e-3)
        self.gap, self.pressure = gap, self.pocket_pressure(gap)

    def flow(self, h: float, p: float) -> float:
        a = 0.5 * AIR_DENSITY * (1.0 + ENTRY_LOSS) / (self.c["w"] * h) ** 2
        length = self.c["d1"] + self.c["d2"]
        b = 12.0 * AIR_DENSITY * AIR_VISCOSITY * length / (self.c["w"] * h**3)
        return (-b + math.sqrt(b * b + 4.0 * a * p)) / (2.0 * a)

    def force(self, h: float, p: float) -> float:
        """Integrate the friction pressure along the parallel slit; the rest is kinetic."""
        c, length = self.c, self.c["d1"] + self.c["d2"]
        slope = 12.0 * AIR_DENSITY * AIR_VISCOSITY * self.flow(h, p) / (c["w"] * h**3)
        return c["w"] * (c["funnel"] * p + 0.5 * slope * length**2)

    def pocket_pressure(self, h: float) -> float:
        def excess(p):
            return self.c["drive"] - self.c["resistance"] * self.flow(h, p) - p

        return brentq(excess, 0.0, self.c["drive"])

    def imbalance(self, h: float) -> float:
        x = 0.5 * (h - self.c["rest"])
        return self.force(h, self.pocket_pressure(h)) - self.k * x

    def threshold(self) -> tuple[float, float]:
        """Return the damping ratio and the frequency in Hz at which a vibration persists."""
        h, p, c = self.gap, self.pressure, self.c
        dh, dp = 1e-5 * h, 1e-5 * p
        q_h = (self.flow(h + dh, p) - self.flow(h - dh, p)) / (2.0 * dh)
        q_p = (self.flow(h, p + dp) - self.flow(h, p - dp)) / (2.0 * dp)
        f_h = (self.force(h + dh, p) - self.force(h - dh, p)) / (2.0 * dh)
        f_p = (self.force(h, p + dp) - self.force(h, p - dp)) / (2.0 * dp)

        def residual(unknown):
            ratio, w = unknown[0], unknown[1] * self.omega
            s = 1j * w
            upstream = s * c["volume"] / STIFFNESS + q_p
            upstream += 1.0 / (c["inertance"] * s + c["resistance"])
            r = 2.0 * ratio * self.m * self.omega
            z = self.m * s * s + r * s + self.k - 2.0 * f_h + 2.0 * f_p * q_h / upstream
            return [z.real / self.k, z.imag / self.k]

        (ratio, w), _, found, _ = fsolve(residual, [0.1, 1.2], full_output=True)
        return (ratio, w * self.omega / (2.0 * math.pi)) if found == 1 else (math.nan, math.nan)


def growth_rates(configs: list[ValveConfig], theories: list[OneMass]) -> np.ndarray:
    """Return the growth rate in 1/s of a small push away from the steady state."""
    states = []
    for theory in theories:
        x = 0.5 * (theory.gap - theory.c["rest"])
        feed = theory.flow(theory.gap, theory.pressure)
        states.append([x, 0.0, x, 0.0, theory.pressure, feed, theory.c["volume"]])
    batch = ValveBatch(configs, DT, 4)
    push = np.array(states)
    push[:, [0, 2]] *= 1.0 + 1e-3
    batch.reset(push)
    signals = batch.run(0.15, np.ones(round(0.15 / (DT * 4)) + 1))
    rates = []
    for theory, gap in zip(theories, signals["gap1"]):
        period = 1.0 / (theory.omega / (2.0 * math.pi))
        n = round(period / signals["dt"])
        blocks = gap[: len(gap) // n * n].reshape(-1, n)
        size = blocks.std(axis=1)[2:]
        t = np.arange(len(size)) * n * signals["dt"]
        use = (size > 1e-9) & (size < 0.02 * theory.gap)
        rates.append(np.polyfit(t[use], np.log(size[use]), 1)[0] if use.sum() > 3 else np.nan)
    return np.array(rates)


def check_threshold() -> bool:
    cases = {
        "constant flow, 90 mL": {**CONSTANT_FLOW, "pressure_pa": 6e4},
        "constant flow, 30 mL": {**CONSTANT_FLOW, "pressure_pa": 6e4, "pocket_ml": 30.0},
        "soft pocket, 5 mL": {"pocket_ml": 5.0, "hold_volume": 1.0},
        "soft pocket, 90 mL": {"hold_volume": 1.0},
    }
    ok = True
    for name, changes in cases.items():
        base = ValveConfig(**{**ONE_MASS, **changes})
        expected, pitch = OneMass(base).threshold()
        if not expected > 0.0:
            print(f"     V1 {name}: the theory has no threshold (damping {expected:.3f})")
            continue
        ratios = expected * np.linspace(0.8, 1.2, 9)
        configs = [dataclasses.replace(base, damping_ratio=float(r)) for r in ratios]
        rates = growth_rates(configs, [OneMass(c) for c in configs])
        slope, offset = np.polyfit(ratios, rates, 1)
        found = -offset / slope
        text = f"V1 {name}: damping {found:.4f}, theory {expected:.4f} at {pitch:.0f} Hz"
        ok &= report(abs(found / expected - 1.0) < 0.05, text)
    return ok


def check_flow() -> bool:
    gaps, pressures = np.array([0.1, 0.3, 1.0, 2.0]) * 1e-3, np.array([500.0, 2800.0, 8000.0])
    cases = list(itertools.product(gaps, pressures))
    config = ValveConfig()
    rest = config.derived()["rest"]
    batch = ValveBatch([config] * len(cases), DT)
    x = [0.5 * (h - rest) for h, _ in cases]
    batch.reset(np.array([[a, 0, a, 0, p, 0, 90e-6] for a, (_, p) in zip(x, cases)]))
    flow = batch.run(DT)["flow"][:, 0]
    slit = ApertureConfig(slit_length_mm=config.edge1_mm + config.edge2_mm)
    expected = np.array([steady_flow(slit, np.array([h]), np.array([p]))[0] for h, p in cases])
    error = np.abs(flow / expected - 1.0).max()
    return report(error < 1e-3, f"V2 flow through lips at rest: largest difference {error:.1e}")


def pitch_of(flow: np.ndarray, dt: float) -> float:
    """Return the rate at which the flow rises through its mean, in Hz."""
    y = flow - flow.mean()
    k = np.nonzero((y[:-1] < 0.0) & (y[1:] >= 0.0))[0]
    t = k + y[k] / (y[k] - y[k + 1])
    return (len(t) - 1) / ((t[-1] - t[0]) * dt) if len(t) > 2 else math.nan


def stored_energy(config: ValveConfig, state: np.ndarray) -> float:
    """Return the energy in the motion and the springs of both lips, without the contact."""
    c, (x1, v1, x2, v2) = config.derived(), state[:4]
    motion = c["m1"] * v1**2 + c["m2"] * v2**2
    return motion + c["k1"] * x1**2 + c["k2"] * x2**2 + c["kc"] * (x1 - x2) ** 2


def check_steady_vibration() -> bool:
    cases = itertools.product((2800.0, 4000.0, 6000.0, 8000.0), (0.0, 800.0))
    configs = [
        ValveConfig(hold_volume=1.0, pressure_pa=p, closing_pressure_pa=c) for p, c in cases
    ]
    coarse, fine = ValveBatch(configs, DT, 4), ValveBatch(configs, DT / 2.0, 8)
    a, b = coarse.run(0.4), fine.run(0.4)
    tail = slice(-round(0.1 / a["dt"]), None)
    end = a["flow"][:, tail]
    moving = np.nonzero(np.ptp(end, axis=1) > 0.05 * end.mean(axis=1))[0]
    print(f"     {len(moving)} of {len(configs)} valves vibrate")
    if len(moving) < 3:
        return report(False, "V3 and V4 need valves that vibrate")

    ends = coarse.state.to_numpy()
    losses, balance, shifts, gaps = [], [], [], []
    for n in moving:
        pitch, other = (pitch_of(s["flow"][n, tail], s["dt"]) for s in (a, b))
        shifts.append(abs(pitch / other - 1.0))
        gaps.append(np.sqrt(((a["flow"][n] - b["flow"][n]) ** 2).mean()))
        gaps[-1] /= np.sqrt((b["flow"][n] ** 2).mean())
        # Over whole periods: in between, the springs hold a part of the work.
        span = round(0.2 * pitch) / pitch
        valve = ValveBatch([configs[n]], DT, 4)
        valve.reset(ends[n : n + 1])
        valve.run(span, np.ones(round(span / a["dt"]) + 1))
        e = {name: float(value[0]) for name, value in valve.energies().items()}
        rest = e["air"] - e["damping"] - e["contact"]
        losses.append(abs(rest) / e["air"])
        change = stored_energy(configs[n], valve.state.to_numpy()[0])
        change -= stored_energy(configs[n], ends[n])
        balance.append(abs(rest - change) / e["air"])
    text = f"V3 work of the air minus the losses over whole periods: {max(losses):.1e} of the work"
    ok = report(max(losses) < 0.01, text)
    ok &= report(max(balance) < 1e-6, f"V3 the same with the stored energy: {max(balance):.1e}")
    ok &= report(max(shifts) < 1e-3, f"V4 pitch with half the time step: {max(shifts):.1e} apart")
    text = f"V4 flow with half the time step: {max(gaps):.1e} apart (rms)"
    return ok & report(max(gaps) < 0.01, text)


def check_interval() -> bool:
    """Check that the recording interval can change between two runs of a batch."""
    config = ValveConfig(hold_volume=1.0, pressure_pa=6000.0)
    batch = ValveBatch([config], DT, 64)
    batch.run(0.3)
    batch.every = 2
    changed = batch.run(0.1)
    kept = ValveBatch([config], DT, 2).run(0.4)["flow"][0, -changed["flow"].shape[1] :]
    error = np.abs(changed["flow"][0] - kept).max() / kept.max()
    return report(error < 1e-9, f"changing the recording interval: {error:.1e} apart")


def check_constant_pressure() -> bool:
    pressures, tones = np.linspace(500.0, 8000.0, 16), np.linspace(-1000.0, 4000.0, 11)
    configs = [
        ValveConfig(pressure_pa=p, closing_pressure_pa=c, **ONE_MASS, **CONSTANT_PRESSURE)
        for p, c in itertools.product(pressures, tones)
    ]
    flow = ValveBatch(configs, DT, 8).run(0.5)["flow"]
    tail = flow[:, -round(0.1 / (DT * 8)) :]
    size = np.ptp(tail, axis=1) / np.maximum(tail.mean(axis=1), 1e-6)
    text = f"V5 one mass at constant pressure: {(size >= 0.05).sum()} of {len(configs)} vibrate"
    return report(size.max() < 0.05, f"{text}, largest swing of the flow {size.max():.1e}")


def check_gas() -> bool:
    configs = [ValveConfig(), ValveConfig(pressure_pa=6000.0), ValveConfig(pocket_ml=30.0)]
    s = ValveBatch(configs, DT, 2).run(1.0)
    dt, volume = s["dt"], s["volume"]
    out = np.trapezoid(s["flow"], dx=dt, axis=1)
    gone = volume[:, 0] - volume[:, -1]
    stored = np.trapezoid(volume * np.gradient(s["pressure"], dt, axis=1), dx=dt, axis=1)
    error = np.abs((out + stored / STIFFNESS) / np.maximum(gone, 1e-9) - 1.0)
    print("     gas out: " + ", ".join(f"{1e6 * q:.1f} mL" for q in out))
    return report(error.max() < 1e-3, f"V6 gas out against the pocket: {error.max():.1e} apart")


def main() -> int:
    init_taichi_cpu()
    checks = (check_threshold, check_flow, check_steady_vibration, check_constant_pressure)
    results = [check() for check in (*checks, check_gas, check_interval)]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
