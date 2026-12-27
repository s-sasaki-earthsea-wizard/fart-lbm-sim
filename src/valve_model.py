"""Self-oscillating valve fed from a pocket of gas, without a flow solver.

Two lips, mirror images of each other, are each split into an upstream edge (1)
and a downstream edge (2) that move separately::

        funnel   edge 1    edge 2
      ________
              \__________________
      pocket    h1        h2        ambient
               __________________
      ________/

The gap is ``h_i = rest_gap + 2 x_i``. Nothing moves the walls but the gas: the
flow is the steady flow through the present gap, as in ``aperture_model``, and
the jet leaves the wall at the narrowest place. The pocket of gas is enclosed by
the wall of the rectum, whose mass and friction lie between the pocket and the
pressure of the abdomen. The inertia of the air in the slit and the air that the
lips displace are neglected; see issue #10 for the equations and the limits.

Many valves are advanced at once with Taichi, in double precision.
"""

import math
from dataclasses import dataclass, fields

import numpy as np
import taichi as ti

from aperture_model import AIR_DENSITY, AIR_VISCOSITY, ENTRY_LOSS

SOUND_SPEED = 343.0  # m/s
STIFFNESS = AIR_DENSITY * SOUND_SPEED**2  # Pa, of the gas in the pocket
SMALLEST_GAP = 1e-6  # m, keeps the friction finite when the lips touch
SEAL = 0.05e-3  # m of overlap over which the pressure is shut out of a contact
RECORDED = ("flow", "gap1", "gap2", "pressure", "volume")
BUDGET = ("air", "damping", "contact")


@dataclass
class ValveConfig:
    """Properties of the valve and of the gas behind it.

    Attributes:
        pressure_pa: Pressure of the abdomen after the ramp.
        ramp_ms: Rise time of the pressure.
        closing_pressure_pa: Pressure on the whole lip that just opens the gap; negative
            if the valve is open at rest.
        frequency_hz: Natural frequency of each edge without the other one.
        damping_ratio: Damping of each edge, relative to the critical one.
        coupling: Spring between the edges, relative to the sum of their own springs.
        contact: Spring of the contact, relative to that of the edge.
        contact_loss: Rise of the contact force per m/s of closing speed.
        mass_per_area: Moving tissue in kg/m^2.
        breadth_mm: Width of the slit across the flow.
        funnel_mm: Part of the upstream edge that always faces the pocket.
        edge1_mm: Length of the narrow part of the upstream edge.
        edge2_mm: Length of the downstream edge.
        pocket_ml: Volume of the gas at the start.
        hold_volume: 1 keeps the volume, for a steady sound; 0 lets the gas run out.
        wall_mass_per_area: Mass of the wall around the pocket in kg/m^2, taken as a sphere.
        wall_damping: Friction of that wall, relative to the critical one.
        feed_inertance: Overrides the mass of the wall, in kg/m^4, if positive.
        feed_resistance: Overrides the friction of the wall, in Pa s/m^3, if positive.
        viscosity_ratio: Viscosity of the gas relative to air.
    """

    pressure_pa: float = 2800.0
    ramp_ms: float = 20.0
    closing_pressure_pa: float = 800.0
    frequency_hz: float = 120.0
    damping_ratio: float = 0.1
    coupling: float = 0.3
    contact: float = 3.0
    contact_loss: float = 1.0
    mass_per_area: float = 5.0
    breadth_mm: float = 10.0
    funnel_mm: float = 2.5
    edge1_mm: float = 2.5
    edge2_mm: float = 5.0
    pocket_ml: float = 90.0
    hold_volume: float = 0.0
    wall_mass_per_area: float = 5.0
    wall_damping: float = 0.3
    feed_inertance: float = 0.0
    feed_resistance: float = 0.0
    viscosity_ratio: float = 1.0

    def __post_init__(self):
        positive = ("frequency_hz", "mass_per_area", "breadth_mm", "edge1_mm", "edge2_mm")
        for name in (*positive, "pocket_ml", "ramp_ms"):
            if not getattr(self, name) > 0.0:
                raise ValueError(f"{name} must be positive")

    def derived(self) -> dict:
        """Return the coefficients of the equations in SI units."""
        w = self.breadth_mm * 1e-3
        funnel, d1, d2 = (x * 1e-3 for x in (self.funnel_mm, self.edge1_mm, self.edge2_mm))
        omega = 2.0 * math.pi * self.frequency_hz
        m1, m2 = self.mass_per_area * w * (funnel + d1), self.mass_per_area * w * d2
        volume = self.pocket_ml * 1e-6
        area = (36.0 * math.pi) ** (1.0 / 3.0) * volume ** (2.0 / 3.0)
        inertance = self.feed_inertance or self.wall_mass_per_area / area
        friction = 2.0 * self.wall_damping * math.sqrt(inertance * STIFFNESS / volume)
        return {
            "w": w,
            "funnel": funnel,
            "d1": d1,
            "d2": d2,
            "m1": m1,
            "m2": m2,
            "k1": m1 * omega**2,
            "k2": m2 * omega**2,
            "r1": 2.0 * self.damping_ratio * m1 * omega,
            "r2": 2.0 * self.damping_ratio * m2 * omega,
            "kc": self.coupling * (m1 + m2) * omega**2,
            "contact": self.contact,
            "loss": self.contact_loss,
            "rest": -2.0 * self.closing_pressure_pa / (self.mass_per_area * omega**2),
            "drive": self.pressure_pa,
            "ramp": self.ramp_ms * 1e-3,
            "volume": volume,
            "hold": self.hold_volume,
            "inertance": inertance,
            "resistance": self.feed_resistance or friction,
            "viscosity": AIR_VISCOSITY * self.viscosity_ratio,
        }


COEFFICIENTS = tuple(ValveConfig().derived())
Coefficients = ti.types.struct(**{name: ti.f64 for name in COEFFICIENTS})
State = ti.types.vector(7, ti.f64)  # x1, v1, x2, v2, pocket pressure, feed flow, volume


@ti.func
def _flow_and_pressure(c, h1, h2, p):
    """Return the flow and the mean pressure on the two edges."""
    g1, g2 = ti.max(h1, SMALLEST_GAP), ti.max(h2, SMALLEST_GAP)
    drive = ti.max(p, 0.0)
    a = 0.5 * AIR_DENSITY * (1.0 + ENTRY_LOSS)
    viscosity = 12.0 * AIR_DENSITY * c.viscosity / c.w
    b1, b2 = viscosity * c.d1 / g1**3, viscosity * c.d2 / g2**3
    narrow = c.w * ti.min(g1, g2)
    b = (b1 + b2) * narrow
    speed = 2.0 * drive / (b + ti.sqrt(b * b + 4.0 * a * drive) + 1e-30)
    flow = speed * narrow
    u1 = flow / (c.w * g1)
    # Behind the narrowest place the jet is free, so the pressure there is ambient.
    p1 = drive - a * u1 * u1 - 0.5 * b1 * flow
    p2 = 0.5 * b2 * flow
    p1 *= ti.min(1.0, ti.max(0.0, 1.0 + h1 / SEAL))
    p2 *= ti.min(1.0, ti.max(0.0, 1.0 + h2 / SEAL))
    return flow, p1, p2


@ti.func
def _contact(c, k, h, v):
    overlap = ti.max(0.0, -0.5 * h)
    return ti.max(0.0, c.contact * k * overlap * (1.0 - c.loss * v))


@ti.func
def _rates(c, s, drive):
    """Return the time derivative of the state and the powers of the energy budget."""
    p = s[4]
    flow, p1, p2 = _flow_and_pressure(c, c.rest + 2.0 * s[0], c.rest + 2.0 * s[2], p)
    air1 = c.w * (c.funnel * p + c.d1 * p1)
    air2 = c.w * c.d2 * p2
    out, power = lip_rates(c, s, drive, flow, air1, air2)
    return out, power, flow


@ti.func
def lip_rates(c, s, drive, flow, air1, air2):
    """Return the rates and the powers for a given flow and given forces of the air.

    Args:
        c: Coefficients of the valve.
        s: State of the valve.
        drive: Pressure of the abdomen.
        flow: Volume flow out of the pocket.
        air1: Force of the air on the upstream edge of one lip.
        air2: Force of the air on the downstream edge of one lip.
    """
    x1, v1, x2, v2, p, feed, volume = s[0], s[1], s[2], s[3], s[4], s[5], s[6]
    h1, h2 = c.rest + 2.0 * x1, c.rest + 2.0 * x2
    touch1, touch2 = _contact(c, c.k1, h1, v1), _contact(c, c.k2, h2, v2)
    pull = c.kc * (x1 - x2)
    out = State(0.0)
    out[0], out[2] = v1, v2
    out[1] = (air1 + touch1 - c.k1 * x1 - c.r1 * v1 - pull) / c.m1
    out[3] = (air2 + touch2 - c.k2 * x2 - c.r2 * v2 + pull) / c.m2
    # The last tenth of the gas is not pressed out: the walls of the pocket meet.
    left = ti.min(1.0, ti.max(0.0, (volume / c.volume - 0.05) / 0.1))
    out[4] = STIFFNESS / volume * (feed - flow)
    out[5] = (drive * left - p - c.resistance * feed) / c.inertance
    out[6] = -feed * (1.0 - c.hold)
    # Both lips move, so every power counts twice.
    power = 2.0 * ti.Vector(
        [air1 * v1 + air2 * v2, c.r1 * v1 * v1 + c.r2 * v2 * v2, -(touch1 * v1 + touch2 * v2)]
    )
    return out, power


def steady_response(
    config: ValveConfig, gap1: np.ndarray, gap2: np.ndarray, pressure: np.ndarray
) -> dict:
    """Apply the law of the flow and of the pressure on the lips to given gaps.

    Args:
        config: Dimensions of the slit and viscosity of the gas.
        gap1: Gap at the upstream edge in m.
        gap2: Gap at the downstream edge in m.
        pressure: Pressure upstream of the slit in Pa.

    Returns:
        The ``flow`` in m^3/s and the mean pressures ``p1`` and ``p2`` on the edges in Pa.
    """
    given = np.stack(np.broadcast_arrays(gap1, gap2, pressure), axis=-1).astype(np.float64)
    result = np.zeros_like(given)
    values = config.derived()
    _respond(given, result, Coefficients(**{name: values[name] for name in COEFFICIENTS}))
    return dict(zip(("flow", "p1", "p2"), result.T))


@ti.kernel
def _respond(given: ti.types.ndarray(), result: ti.types.ndarray(), c: Coefficients):
    for n in range(given.shape[0]):
        flow, p1, p2 = _flow_and_pressure(c, given[n, 0], given[n, 1], given[n, 2])
        result[n, 0], result[n, 1], result[n, 2] = flow, p1, p2


@ti.data_oriented
class ValveBatch:
    """Advances many valves at once.

    Args:
        configs: One configuration per valve.
        dt: Time step in s.
        every: Steps between two recorded samples.
    """

    def __init__(self, configs: list[ValveConfig], dt: float, every: int = 1):
        self.configs, self.dt, self.every = configs, dt, every
        n = len(configs)
        self.coefficients = Coefficients.field(shape=n)
        table = [c.derived() for c in configs]
        for name in COEFFICIENTS:
            values = np.array([row[name] for row in table], np.float64)
            getattr(self.coefficients, name).from_numpy(values)
        self.state = State.field(shape=n)
        self.budget = ti.Vector.field(3, ti.f64, n)
        self.reset()

    def reset(self, state: np.ndarray | None = None) -> None:
        """Set the state, by default to lips at rest and a pocket without pressure."""
        if state is None:
            state = np.array([resting_state(c) for c in self.configs])
        self.state.from_numpy(state)
        self.budget.fill(0.0)
        self.time = 0.0

    def run(self, duration: float, drive: np.ndarray | None = None) -> dict:
        """Advance all valves and return the recorded signals.

        Args:
            duration: Time to advance in s.
            drive: Pressure of the abdomen relative to ``pressure_pa`` at every
                recorded sample and at the end, in place of the ramp.

        Returns:
            Arrays of shape ``(valves, samples)`` named as in ``RECORDED``, in SI units,
            and the time step ``dt`` between the samples.
        """
        samples = round(duration / (self.dt * self.every))
        given = np.zeros(samples + 1) if drive is None else np.asarray(drive, np.float64)
        if len(given) != samples + 1:
            raise ValueError(f"drive must have {samples + 1} values")
        shape = (len(self.configs), samples, len(RECORDED))
        history = np.zeros(shape, np.float32 if samples * shape[0] > 5e7 else np.float64)
        self._advance(history, given, self.time, self.dt, self.every, drive is not None)
        self.time += samples * self.every * self.dt
        result = {name: history[..., k] for k, name in enumerate(RECORDED)}
        return {**result, "dt": self.dt * self.every}

    def energies(self) -> dict:
        """Return the work of the air and the losses since the last reset, in J."""
        return dict(zip(BUDGET, self.budget.to_numpy().T))

    @ti.kernel
    def _advance(
        self,
        history: ti.types.ndarray(),
        given: ti.types.ndarray(),
        start: ti.f64,
        dt: ti.f64,
        every: ti.i32,
        use: ti.i32,
    ):
        # The step and the interval are arguments: Taichi would compile attributes in.
        for n in range(self.state.shape[0]):
            c, s, spent = self.coefficients[n], self.state[n], self.budget[n]
            for k in range(history.shape[1]):
                flow = _rates(c, s, 0.0)[2]
                history[n, k, 0] = flow
                history[n, k, 1] = c.rest + 2.0 * s[0]
                history[n, k, 2] = c.rest + 2.0 * s[2]
                history[n, k, 3] = s[4]
                history[n, k, 4] = s[6]
                for j in range(every):
                    drive = ti.Vector.zero(ti.f64, 3)  # at the start, middle and end
                    for q in ti.static(range(3)):
                        part = (j + 0.5 * q) / every
                        t = start + (k + part) * every * dt
                        rise = 0.5 - 0.5 * ti.cos(math.pi * ti.min(t / c.ramp, 1.0))
                        level = given[k] + (given[k + 1] - given[k]) * part
                        drive[q] = c.drive * (level if use else rise)
                    a, pa, _ = _rates(c, s, drive[0])
                    b, pb, _ = _rates(c, s + 0.5 * dt * a, drive[1])
                    d, pd, _ = _rates(c, s + 0.5 * dt * b, drive[1])
                    e, pe, _ = _rates(c, s + dt * d, drive[2])
                    s += dt / 6.0 * (a + 2.0 * b + 2.0 * d + e)
                    spent += dt / 6.0 * (pa + 2.0 * pb + 2.0 * pd + pe)
            self.state[n], self.budget[n] = s, spent


def resting_state(config: ValveConfig) -> list[float]:
    """Return the state of the valve before the pressure rises."""
    c = config.derived()
    # Closed lips press on each other: the contact carries part of the closing force.
    x = -0.5 * c["rest"] * c["contact"] / (1.0 + c["contact"]) if c["rest"] < 0.0 else 0.0
    return [x, 0.0, x, 0.0, 0.0, 0.0, c["volume"]]


def field_names() -> list[str]:
    """Return the names of the parameters of a valve."""
    return [f.name for f in fields(ValveConfig)]
