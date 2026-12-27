"""Jet through a pair of lips whose upstream and downstream edges move separately.

The lips replace the walls of the slit in ``lbm_solver``::

        mouth  edge 1   edge 2
        |                        x0 ... x1 from left to right
         \\            ________
          \\__________|              outlet
              gap 1    gap 2
           __________  ________
          /          |
         /

The mouth is a slope that moves with the upstream edge; a right-angled mouth is
available to tell the loss at the entry apart. The force of the air on the lips
is measured at every step, either while the lips follow a given motion
(``ValveJet``) or to move the lips themselves (``CoupledJet``).
"""

from dataclasses import dataclass

import numpy as np
import taichi as ti

from lbm_solver import AIR_DENSITY, OPPOSITE, WALL_TAPER, C, JetConfig, JetSolver
from valve_model import COEFFICIENTS, Coefficients, State, ValveConfig, lip_rates

PARTS = ("mouth", "edge1", "edge2")
# Whole force across the flow, with the friction on the slope and on the steps; the part
# that crosses the faces along the flow; the same from the pressure in the next cell.
MEASURES = ("force", "face", "near")
PROBE_MM = (1.0, 8.0)  # upstream of the slit and off the axis; the speed is low there


@dataclass
class LipShape:
    """Dimensions of the lips along and across the flow.

    Attributes:
        funnel_mm: Length of the mouth.
        edge1_mm: Length of the upstream edge.
        edge2_mm: Length of the downstream edge.
        mouth_height_mm: Distance by which each lip draws back at the start of the mouth.
        mouth: ``"slope"`` for a straight slope, ``"step"`` for a right angle.
    """

    funnel_mm: float = 2.5
    edge1_mm: float = 2.5
    edge2_mm: float = 5.0
    mouth_height_mm: float = 2.5
    mouth: str = "slope"

    def __post_init__(self):
        if self.mouth not in ("slope", "step"):
            raise ValueError("mouth must be 'slope' or 'step'")

    @property
    def length_mm(self) -> float:
        """Length of the whole slit."""
        return self.funnel_mm + self.edge1_mm + self.edge2_mm


@dataclass
class LipMotion:
    """Motion of the lips at every step; the two lips mirror each other.

    Attributes:
        gap1_m: Gap at the upstream edge; zero or less closes it.
        gap2_m: Gap at the downstream edge.
        pressure_pa: Pressure at the inlet of the chamber.
    """

    gap1_m: np.ndarray
    gap2_m: np.ndarray
    pressure_pa: np.ndarray


@ti.data_oriented
class ValveJet(JetSolver):
    """Jet through lips that follow a given motion.

    Args:
        config: Parameters of the jet; the slit takes its length from the lips.
        duration_ms: Time to simulate.
        lips: Dimensions of the lips.
        motion: Function of the time step in s and the number of steps that gives the motion.
    """

    def __init__(self, config: JetConfig, duration_ms: float, lips: LipShape, motion):
        self.lips = lips
        if abs(config.slit_length_mm - lips.length_mm) > 1e-9:
            raise ValueError("slit_length_mm must be the length of the lips")
        super().__init__(config, duration_ms, motion)
        self.force_scale = AIR_DENSITY * self.dx**3 / self.dt**2  # N per m of breadth
        self.columns = self.x1 - self.x0
        self.first = self._cells(lips.funnel_mm)
        self.second = self.first + self._cells(lips.edge1_mm)
        self.probe = (self.x0 - self._cells(PROBE_MM[0]), self._cells(PROBE_MM[1]))

        extra = np.zeros(self.columns, np.float32)
        height = lips.mouth_height_mm / config.dx_mm
        along = (np.arange(self.first) + 0.5) / self.first
        extra[: self.first] = height * (1.0 - along) if lips.mouth == "slope" else height
        self.extra = ti.field(ti.f32, self.columns)
        self.extra.from_numpy(extra)
        self.half = ti.field(ti.f32, self.columns)
        self.surface_speed = ti.field(ti.f32, self.columns)
        self.wall = ti.Vector.field(4, ti.f32, ())  # half gap and speed of both edges
        self.inlet = ti.field(ti.f32, ())
        self.inflow = ti.field(ti.f32, ())
        shape = (len(MEASURES), 2, len(PARTS))  # the second index is the lower or upper lip
        self.force = ti.field(ti.f32, shape)
        self.force_history = ti.field(ti.f32, (self.max_steps, *shape))
        self.section_history = ti.field(ti.f32, (self.max_steps, 2))  # upstream, inflow

    def _prepare_walls(self, motion: LipMotion) -> None:
        """Convert the motion to lattice units and reserve the cells it needs."""
        halves = [0.5 * np.maximum(g, 0.0) / self.dx for g in (motion.gap1_m, motion.gap2_m)]
        self.path = np.stack([halves[0], np.gradient(halves[0]), halves[1], np.gradient(halves[1])])
        self.drive = motion.pressure_pa / self.pressure_scale
        self._reserve(max(float(h.max()) for h in halves))

    def _reserve(self, widest: float) -> None:
        """Reserve the band of cells for lips that open up to ``widest`` cells each."""
        self.travel = widest + self.lips.mouth_height_mm / self.config.dx_mm + 4.0
        band = int(np.ceil(self.travel)) + WALL_TAPER
        self.y0, self.y1 = self.ny // 2 - band, self.ny - self.ny // 2 + band

    def advance(self, steps: int) -> None:
        """Advance the simulation, recording the signals at every step."""
        if self.steps_done + steps > self.max_steps:
            raise ValueError("the signal history is too short")
        for _ in range(steps):
            self._move(self.steps_done)
            self._step(self.f[0], self.f[1], 0.0, 0.0, 0.0)
            self.f.reverse()
            self._record(self.f[0], self.steps_done, 0.0)
            self._measure(self.f[0], self.steps_done)
            self.steps_done += 1

    def _move(self, k: int) -> None:
        self._place(ti.Vector([float(v) for v in self.path[:, k]]), float(self.drive[k]))

    def _walls(self) -> tuple[float, float]:
        return 0.0, 0.0  # the shape is in the fields

    def signals(self) -> dict:
        """Return the recorded signals per unit breadth, in SI units.

        Returns:
            Those of ``JetSolver``; the names in ``MEASURES``, outward on the lower and upper
            lip in N/m with shape ``(steps, 2, 3)`` and parts as in ``PARTS``; ``upstream``,
            the total pressure just upstream in Pa; and ``inflow`` into the chamber in m^2/s.
        """
        n = self.steps_done
        force = self.force_history.to_numpy()[:n].astype(np.float64) * self.force_scale
        section = self.section_history.to_numpy()[:n].astype(np.float64)
        return {
            **super().signals(),
            **{name: force[:, k] for k, name in enumerate(MEASURES)},
            "upstream": section[:, 0] * self.pressure_scale,
            "inflow": section[:, 1] * self.velocity_scale * self.dx,
        }

    @ti.func
    def _part(self, x):
        j = x - self.x0
        return ti.select(j < self.first, 0, ti.select(j < self.second, 1, 2))

    @ti.func
    def _solid_fraction(self, x, y, half):
        """Fraction of a cell of the slit band that is covered by the lips."""
        center = ti.abs(y + 0.5 - 0.5 * self.ny)
        return ti.min(1.0, ti.max(0.0, center + 0.5 - self.half[x - self.x0]))

    @ti.func
    def _surface_speed(self, x, speed):
        return self.surface_speed[x - self.x0]

    @ti.func
    def _inlet(self, drho_in):
        return self.inlet[None]

    @ti.func
    def _note_wall(self, x, y, half, out, blended):
        # Momentum that a partly covered cell receives from the wall.
        if self._solid_fraction(x, y, half) < 1.0:
            gain = 0.0
            for i in ti.static(range(9)):
                gain += C[i][1] * (blended[i] - out[i])
            upper = ti.cast(2 * y >= self.ny, ti.i32)
            for m in ti.static(range(2)):
                self.force[m, upper, self._part(x)] -= (2 * upper - 1) * gain

    @ti.func
    def _shape_walls(self):
        """Give every column of the lips its gap and speed, and forget the last forces."""
        for m, upper, part in self.force:
            self.force[m, upper, part] = 0.0
        for j in self.half:
            wall = self.wall[None]
            if j < self.second:
                self.half[j] = wall[0] + self.extra[j]
                self.surface_speed[j] = wall[1]
            else:
                self.half[j] = wall[2]
                self.surface_speed[j] = wall[3]

    @ti.kernel
    def _place(self, wall: ti.types.vector(4, ti.f32), drho_in: ti.f32):
        self.wall[None] = wall
        self.inlet[None] = drho_in
        self._shape_walls()

    @ti.kernel
    def _measure(self, f: ti.template(), t: ti.i32):
        reach = int(self.travel) + 2
        middle = self.ny // 2
        for x, y in ti.ndrange((self.x0, self.x1), (middle - reach, middle + reach)):
            solid = self._solid_fraction(x, y, 0.0)
            upper = ti.cast(2 * y >= self.ny, ti.i32)
            side = 2 * upper - 1
            ahead = self._solid_fraction(x, y + side, 0.0)
            if solid < 1.0:
                # Momentum that crosses the links between this cell and the inside of a lip.
                for i in ti.static(range(9)):
                    if ti.static(C[i][1] != 0):
                        xs, ys = x + C[i][0], y + C[i][1]
                        crossing = f[x, y][i] + f[xs, ys][OPPOSITE[i]]
                        if xs >= self.x0 and xs < self.x1:
                            if self._solid_fraction(xs, ys, 0.0) >= 1.0:
                                self.force[0, upper, self._part(xs)] += side * C[i][1] * crossing
                        if ahead >= 1.0 and C[i][1] == side:
                            self.force[1, upper, self._part(x)] += crossing
            if solid <= 0.0 and ahead > 0.0:
                self.force[2, upper, self._part(x)] += f[x, y].sum() / 3.0
        total = 0.0
        for y in range(1, self.ny - 1):
            g = f[1, y]
            total += g[1] - g[3] + g[5] - g[6] - g[7] + g[8]
        self.inflow[None] = total
        for _ in range(1):
            upstream = 0.0
            for side in ti.static((-1, 1)):
                drho, ux, uy = self._moments(f[self.probe[0], middle + side * self.probe[1]])
                upstream += 0.5 * (drho + 1.5 * (ux * ux + uy * uy))
            self.section_history[t, 0] = upstream
            self.section_history[t, 1] = self.inflow[None]
        for m, upper, part in self.force:
            self.force_history[t, m, upper, part] = self.force[m, upper, part]


@ti.data_oriented
class CoupledJet(ValveJet):
    """Jet and lips that move each other, fed from a pocket of gas.

    The chamber of the flow solver is a part of the pocket: its volume is taken off
    that of the pocket, and the pressure of the pocket acts at the inlet of the chamber.

    Args:
        config: Parameters of the jet.
        duration_ms: Time to simulate.
        lips: Dimensions of the lips, which must agree with those of the valve.
        valve: Properties of the lips and of the pocket.
        start: State of the valve at the start, as in ``valve_model``.
        release_ms: Time for which the lips are held while the pressure rises.
        widest_mm: Largest gap for which cells are reserved.
    """

    def __init__(
        self,
        config: JetConfig,
        duration_ms: float,
        lips: LipShape,
        valve: ValveConfig,
        start: np.ndarray,
        release_ms: float,
        widest_mm: float = 5.0,
    ):
        for name in ("funnel_mm", "edge1_mm", "edge2_mm"):
            if getattr(valve, name) != getattr(lips, name):
                raise ValueError(f"{name} differs between the valve and the lips")
        self.valve, self.widest_mm = valve, widest_mm
        super().__init__(config, duration_ms, lips, lambda dt, steps: None)
        values = valve.derived()
        chamber = self.x0 * self.ny * self.dx**2 * values["w"]
        values["volume"] -= chamber
        if values["volume"] <= 0.0:
            raise ValueError("the pocket is smaller than the chamber of the flow solver")
        self.coefficients = Coefficients.field(shape=())
        self.coefficients[None] = Coefficients(**{n: values[n] for n in COEFFICIENTS})
        self.state = State.field(shape=())
        self.state[None] = [*start[:6], values["volume"]]
        self.release = self.steps_for(release_ms)
        self.lip_history = ti.field(ti.f32, (self.max_steps, 3))  # gaps, pressure

    def _prepare_walls(self, motion: None) -> None:
        self._reserve(0.5 * self.widest_mm / self.config.dx_mm)

    def _move(self, k: int) -> None:
        ramp = min(k * self.dt / (self.valve.ramp_ms * 1e-3), 1.0)
        drive = self.valve.pressure_pa * 0.5 * (1.0 - np.cos(np.pi * ramp))
        self._couple(k, float(drive), int(k >= self.release))

    def signals(self) -> dict:
        """Return the signals of ``ValveJet`` with ``gap1``, ``gap2`` (m) and ``pocket`` (Pa)."""
        lips = self.lip_history.to_numpy()[: self.steps_done].astype(np.float64)
        return {**super().signals(), "gap1": lips[:, 0], "gap2": lips[:, 1], "pocket": lips[:, 2]}

    @ti.kernel
    def _couple(self, k: ti.i32, drive: ti.f64, free: ti.i32):
        for _ in range(1):
            c, s = self.coefficients[None], self.state[None]
            push = ti.Vector.zero(ti.f64, 3)
            for part in ti.static(range(3)):
                push[part] = 0.5 * (self.force[0, 0, part] + self.force[0, 1, part])
            push *= self.force_scale * c.w
            flow = self.inflow[None] * self.velocity_scale * self.dx * c.w
            rate = lip_rates(c, s, drive, flow, push[0] + push[1], push[2])[0]
            # The speeds are advanced first, which keeps the energy of a free spring. Lips
            # that are held start and stay without speed.
            s += self.dt * rate * ti.Vector([0, free, 0, free, 1, 1, 0])
            s += self.dt * ti.Vector([s[1], 0.0, s[3], 0.0, 0.0, 0.0, 0.0])
            self.state[None] = s
            gap1, gap2 = c.rest + 2.0 * s[0], c.rest + 2.0 * s[2]
            self.lip_history[k, 0], self.lip_history[k, 1] = gap1, gap2
            self.lip_history[k, 2] = s[4]
            self.inlet[None] = s[4] / self.pressure_scale
            for i in ti.static(range(2)):
                gap = ti.select(i == 0, gap1, gap2)
                speed = ti.select(gap > 0.0, s[2 * i + 1], 0.0)
                self.wall[None][2 * i] = ti.max(gap, 0.0) * 0.5 / self.dx
                self.wall[None][2 * i + 1] = speed * self.dt / self.dx
        self._shape_walls()
