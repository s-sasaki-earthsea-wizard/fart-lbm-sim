"""D2Q9 TRT solver for a pressure-driven jet through a slit, fixed or moving.

Layout (x to the right, jet along +x)::

    +-----------+#####+-------------------+
    |           |#####|                   |
    | reservoir   slit        ambient     |
    |           |#####|                   |
    +-----------+#####+-------------------+

Populations are stored as deviations ``f_i - w_i``, so that small acoustic
signals are not rounded off against the background density in single precision.

Moving walls use the partially saturated method (Noble & Torczynski 1998): the
collision is blended with a bounce-back according to the fraction of the cell
that is solid, so that a wall can cross the grid without abrupt jumps. Cells that
are solid as a whole reflect the air with the speed of the wall (Ladd 1994).
"""

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import numpy as np
import taichi as ti

from fsi_wall import WallMotion

C = ((0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1))
W = (4 / 9, *(1 / 9,) * 4, *(1 / 36,) * 4)
OPPOSITE = (0, 3, 4, 1, 2, 7, 8, 5, 6)
LATTICE_CS = 1.0 / math.sqrt(3.0)
TRT_MAGIC = 3.0 / 16.0  # places the half-way bounce-back wall exactly (Poiseuille)

SOUND_SPEED = 343.0  # m/s
AIR_DENSITY = 1.2  # kg/m^3
AIR_VISCOSITY = 1.5e-5  # m^2/s
MAX_LATTICE_SPEED = 0.6  # above this the run is considered to have diverged
WALL_TAPER = 40  # cells over which the wall velocity falls to zero inside the wall


@dataclass
class JetConfig:
    """Physical and numerical parameters of the jet.

    Attributes:
        dx_mm: Grid spacing.
        width_mm: Domain size along the jet.
        height_mm: Domain size across the jet.
        tau: Relaxation time that sets the viscosity.
        reservoir_mm: Length of the pressurized chamber upstream of the slit.
        slit_length_mm: Length of the slit along the jet.
        slit_opening_mm: Gap between the two walls of the slit; with moving walls,
            only a reference for the Reynolds number.
        pressure_pa: Reservoir gauge pressure after the ramp; with moving walls,
            only a reference for the Bernoulli speed.
        ramp_ms: Duration of the raised-cosine pressure ramp of a fixed slit.
        wall_tilt_mm: Extra distance of each moving wall from the axis at the upstream end
            of the slit. Parallel walls would cross the grid all at once, which clicks.
        mics_mm: Microphone positions [along, across], from the slit exit center. Keep
            them off the jet axis, where passing vortices drown the sound.
        sponge_mm: Thickness of the sponge at the ambient boundaries.
        sponge_strength: Relaxation per step toward the ambient state at the edge.
        drag_mm: Thickness of the layer that slows vortices before the ambient boundaries.
        drag_strength: Fraction of the velocity removed per step at the edge.
        viscous_sponge_mm: Thickness of the extra viscosity at the ambient boundaries.
        inlet_sponge_mm: Thickness of the extra viscosity at the inlet.
        viscous_sponge_tau: Increase of tau at the edge of the viscous sponges.
    """

    dx_mm: float = 0.125
    width_mm: float = 128.0
    height_mm: float = 96.0
    tau: float = 0.51
    reservoir_mm: float = 32.0
    slit_length_mm: float = 10.0
    slit_opening_mm: float = 2.0
    pressure_pa: float = 2800.0
    ramp_ms: float = 2.0
    wall_tilt_mm: float = 0.125
    mics_mm: list = field(default_factory=lambda: [[25.0, 30.0]])
    sponge_mm: float = 10.0
    sponge_strength: float = 0.1
    drag_mm: float = 40.0
    drag_strength: float = 0.002
    viscous_sponge_mm: float = 12.0
    inlet_sponge_mm: float = 8.0
    viscous_sponge_tau: float = 0.8


class DivergedError(RuntimeError):
    """Raised when the flow field becomes unphysical."""


@ti.data_oriented
class JetSolver:
    """Time-steps the jet and records its signals on the GPU at every step.

    Args:
        config: Parameters of the jet.
        duration_ms: Time to simulate, which sets the capacity of the signal history.
        motion: Function of the time step in s and the number of steps that gives the
            motion of the walls; None keeps the slit fixed.
    """

    def __init__(
        self,
        config: JetConfig,
        duration_ms: float,
        motion: Callable[[float, int], WallMotion] | None = None,
    ):
        self.config = config
        self.dx = config.dx_mm * 1e-3
        self.dt = self.dx * LATTICE_CS / SOUND_SPEED
        self.pressure_scale = AIR_DENSITY * SOUND_SPEED**2  # Pa per unit density deviation
        self.velocity_scale = self.dx / self.dt  # m/s per lattice speed
        self.max_steps = self.steps_for(duration_ms)
        self.steps_done = 0

        self.nx = self._cells(config.width_mm)
        self.ny = self._cells(config.height_mm)
        self.x0 = self._cells(config.reservoir_mm)
        self.x1 = self.x0 + self._cells(config.slit_length_mm)
        self.opening = self._cells(config.slit_opening_mm)
        self.y0 = (self.ny - self.opening) // 2
        self.y1 = self.y0 + self.opening
        self.moving = motion is not None
        self.travel = 0.0
        if self.moving:
            self._prepare_walls(motion(self.dt, self.max_steps))
        self.drho_in = config.pressure_pa / self.pressure_scale
        self.ramp_steps = max(1.0, config.ramp_ms * 1e-3 / self.dt)

        self.tilt = config.wall_tilt_mm / config.dx_mm
        self.sponge = float(self._cells(config.sponge_mm))
        self.drag = float(self._cells(config.drag_mm))
        self.viscous_sponge = float(self._cells(config.viscous_sponge_mm))
        self.inlet_sponge = float(self._cells(config.inlet_sponge_mm))

        self.mics = [
            (self.x1 + self._cells(x), self.ny // 2 + self._cells(y)) for x, y in config.mics_mm
        ]
        self._validate()

        shape = (self.nx, self.ny)
        layout = ti.Layout.SOA
        self.f = [ti.Vector.field(9, ti.f32, shape, layout=layout) for _ in range(2)]
        self.flow_history = ti.field(ti.f32, self.max_steps)
        self.mic_history = ti.field(ti.f32, (len(self.mics), self.max_steps))
        self.view = None
        self._perturb(self.f[0])

    def _cells(self, length_mm: float) -> int:
        return round(length_mm / self.config.dx_mm)

    def _prepare_walls(self, motion: WallMotion) -> None:
        """Convert the motion to lattice units and reserve the cells it needs."""
        half = 0.5 * motion.opening_m / self.dx
        self.half_opening = half
        self.wall_speed = np.gradient(half)
        self.drive = motion.pressure_pa / self.pressure_scale
        tilt = self.config.wall_tilt_mm / self.config.dx_mm
        self.travel = float(half.max()) + tilt + 4.0
        # The slit becomes a band of cells that holds the moving parts of the walls.
        band = math.ceil(self.travel) + WALL_TAPER
        self.y0, self.y1 = self.ny // 2 - band, self.ny - self.ny // 2 + band

    def _validate(self) -> None:
        if self.config.tau <= 0.5:
            raise ValueError("tau must be larger than 0.5")
        if self.opening < 1 or self.y0 < 1 or self.x0 < 1 or self.x1 <= self.x0:
            raise ValueError("the slit must be at least one cell wide and inside the domain")
        if self.x1 + 2 * self.sponge >= self.nx:
            raise ValueError("the domain is too short for the slit and the sponge")
        for x, y in self.mics:
            edge = min(self.nx - 1 - x, y, self.ny - 1 - y)
            if x < self.x1 or edge < max(self.sponge, self.viscous_sponge):
                raise ValueError(f"microphone at cell ({x}, {y}) is in a wall or in a sponge")

    @property
    def viscosity(self) -> float:
        """Kinematic viscosity in m^2/s."""
        return (self.config.tau - 0.5) / 3.0 * self.dx**2 / self.dt

    @property
    def bernoulli_speed(self) -> float:
        """Lossless jet speed in m/s for the configured pressure."""
        return math.sqrt(2.0 * self.config.pressure_pa / AIR_DENSITY)

    @property
    def time_ms(self) -> float:
        """Simulated time in ms."""
        return self.steps_done * self.dt * 1e3

    def steps_for(self, time_ms: float) -> int:
        """Convert a duration in ms to a number of steps."""
        return round(time_ms * 1e-3 / self.dt)

    def describe(self) -> dict:
        """Return the derived parameters of the run."""
        speed = self.bernoulli_speed
        return {
            "config": asdict(self.config),
            "grid": [self.nx, self.ny],
            "dt_s": self.dt,
            "viscosity_ratio_to_air": self.viscosity / AIR_VISCOSITY,
            "bernoulli_speed_m_s": speed,
            "bernoulli_mach": speed / SOUND_SPEED,
            "reynolds": speed * self.opening * self.dx / self.viscosity,
        }

    def advance(self, steps: int) -> None:
        """Advance the simulation, recording the signals at every step."""
        if self.steps_done + steps > self.max_steps:
            raise ValueError("the signal history is too short")
        for _ in range(steps):
            half, speed = self._walls()
            self._step(self.f[0], self.f[1], self._inlet_density(), half, speed)
            self.f.reverse()
            self._record(self.f[0], self.steps_done, half)
            self.steps_done += 1

    def _walls(self) -> tuple[float, float]:
        """Return half of the opening and its rate of change, in lattice units."""
        if not self.moving:
            return 0.0, 0.0
        k = min(self.steps_done, self.max_steps - 1)
        return float(self.half_opening[k]), float(self.wall_speed[k])

    def _inlet_density(self) -> float:
        if self.moving:
            return float(self.drive[self.steps_done])
        phase = min(1.0, (self.steps_done + 1) / self.ramp_steps)
        return self.drho_in * 0.5 * (1.0 - math.cos(math.pi * phase))

    def check(self) -> float:
        """Return the peak Mach number, reading one value back from the GPU.

        Raises:
            DivergedError: If the flow field has diverged.
        """
        speed = self._max_speed(self.f[0])
        if not speed < MAX_LATTICE_SPEED:
            raise DivergedError(f"diverged by t = {self.time_ms:.2f} ms")
        return speed / LATTICE_CS

    def signals(self) -> dict:
        """Return the recorded signals.

        Returns:
            ``flow`` is the volume flow per unit depth out of the slit in m^2/s
            (mass flow divided by the ambient density), with shape ``(steps,)``.
            ``mics`` is the gauge pressure in Pa, with shape ``(mics, steps)``.
        """
        n = self.steps_done
        flow = self.flow_history.to_numpy()[:n].astype(np.float64)
        mics = self.mic_history.to_numpy()[:, :n].astype(np.float64)
        return {
            "flow": flow * self.velocity_scale * self.dx,
            "mics": mics * self.pressure_scale,
        }

    def snapshot(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the gauge pressure (Pa) and vorticity (1/s); walls are NaN."""
        if self.view is None:
            self.view = ti.Vector.field(2, ti.f32, (self.nx, self.ny))
        self._fill_view(self.f[0], self._walls()[0])
        view = self.view.to_numpy()
        return view[..., 0] * self.pressure_scale, view[..., 1] / self.dt

    @ti.func
    def _solid(self, x, y):
        wall = x >= self.x0 and x < self.x1 and (y < self.y0 or y >= self.y1)
        chamber = x < self.x0 and (y < 1 or y >= self.ny - 1)
        return wall or chamber

    @ti.func
    def _solid_fraction(self, x, y, half):
        """Fraction of a cell of the slit band that is covered by the moving walls."""
        # The last column gets no extra opening, so that the slit closes completely.
        along = (x - self.x0) / ti.max(1, self.x1 - 1 - self.x0)
        extra = self.tilt * (1.0 - along)
        center = ti.abs(y + 0.5 - 0.5 * self.ny)
        return ti.min(1.0, ti.max(0.0, center + 0.5 - half - extra))

    # Subclasses with other walls override _solid_fraction and the next three.
    @ti.func
    def _surface_speed(self, x, speed):
        """Speed at which the walls move away from the axis in a column."""
        return speed

    @ti.func
    def _inlet(self, drho_in):
        """Density deviation at the inlet."""
        return drho_in

    @ti.func
    def _note_wall(self, x, y, half, out, blended):
        """Called with the populations of a wall cell before and after the wall acts."""

    @ti.func
    def _equilibrium(self, drho, ux, uy):
        g = ti.Vector.zero(ti.f32, 9)
        usq = ux * ux + uy * uy
        for i in ti.static(range(9)):
            cu = C[i][0] * ux + C[i][1] * uy
            g[i] = W[i] * (drho + (1.0 + drho) * (3.0 * cu + 4.5 * cu * cu - 1.5 * usq))
        return g

    @ti.func
    def _moments(self, g):
        drho, mx, my = 0.0, 0.0, 0.0
        for i in ti.static(range(9)):
            drho += g[i]
            mx += C[i][0] * g[i]
            my += C[i][1] * g[i]
        return drho, mx / (1.0 + drho), my / (1.0 + drho)

    @ti.kernel
    def _perturb(self, f: ti.template()):
        # A tiny asymmetry lets the jet instability develop.
        for x, y in f:
            for i in ti.static(range(9)):
                f[x, y][i] = W[i] * 1e-6 * (ti.random() - 0.5)

    @ti.kernel
    def _step(
        self,
        src: ti.template(),
        dst: ti.template(),
        drho_in: ti.f32,
        half: ti.f32,
        speed: ti.f32,
    ):
        for x, y in dst:
            if self._solid(x, y):
                dst[x, y] = ti.Vector.zero(ti.f32, 9)
            elif x == 0:
                _, ux, uy = self._moments(src[1, y])
                dst[x, y] = self._equilibrium(self._inlet(drho_in), ux, uy)
            elif x == self.nx - 1 or y == 0 or y == self.ny - 1:
                xs, ys = ti.min(x, self.nx - 2), ti.max(1, ti.min(y, self.ny - 2))
                _, ux, uy = self._moments(src[xs, ys])
                dst[x, y] = self._equilibrium(0.0, ux, uy)
            else:
                g = self._stream(src, x, y)
                out = self._collide(x, y, g)
                if ti.static(self.moving):
                    if x >= self.x0 and x < self.x1:
                        blended = self._blend_wall(x, y, g, out, half, speed)
                        self._note_wall(x, y, half, out, blended)
                        out = blended
                dst[x, y] = out

    @ti.func
    def _stream(self, src, x, y):
        g = ti.Vector.zero(ti.f32, 9)
        for i in ti.static(range(9)):
            xs, ys = x - C[i][0], y - C[i][1]
            if self._solid(xs, ys):
                g[i] = src[x, y][OPPOSITE[i]]  # half-way bounce-back
            else:
                g[i] = src[xs, ys][i]
        return g

    @ti.func
    def _collide(self, x, y, g):
        drho, ux, uy = self._moments(g)
        geq = self._equilibrium(drho, ux, uy)

        # Distance to the open ambient boundary; the reservoir side has none.
        dist = 1e6
        if x >= self.x1:
            dist = ti.cast(ti.min(self.nx - 1 - x, ti.min(y, self.ny - 1 - y)), ti.f32)

        ramp = ti.max(
            0.0, ti.max(1.0 - dist / self.viscous_sponge, 1.0 - x / self.inlet_sponge)
        )
        tau = self.config.tau + self.config.viscous_sponge_tau * ramp * ramp
        om_even = 1.0 / tau
        om_odd = 1.0 / (0.5 + TRT_MAGIC / (tau - 0.5))
        out = ti.Vector.zero(ti.f32, 9)
        for i in ti.static(range(9)):
            a, b = g[i] - geq[i], g[OPPOSITE[i]] - geq[OPPOSITE[i]]
            out[i] = g[i] - 0.5 * om_even * (a + b) - 0.5 * om_odd * (a - b)

        # Slow the vortices gently: an abrupt stop would act like a wall and
        # send them back toward the microphone.
        if dist < self.drag:
            s = 1.0 - dist / self.drag
            keep = 1.0 - self.config.drag_strength * s * s
            out += self._equilibrium(drho, keep * ux, keep * uy) - geq
            ux *= keep
            uy *= keep
        # Relax the density to ambient, keeping the velocity.
        if dist < self.sponge:
            s = 1.0 - dist / self.sponge
            out -= self.config.sponge_strength * s * s * (out - self._equilibrium(0.0, ux, uy))
        return out

    @ti.func
    def _blend_wall(self, x, y, g, out, half, speed):
        solid = self._solid_fraction(x, y, half)
        res = out
        if solid > 0.0:
            # The inside of the wall moves with its surface, so that no pressure
            # builds up behind it, and comes to rest far from the slit.
            offset = y + 0.5 - 0.5 * self.ny
            depth = ti.max(0.0, ti.abs(offset) - self.travel)
            vy = self._surface_speed(x, speed) * ti.max(0.0, 1.0 - depth / WALL_TAPER)
            if offset < 0.0:
                vy = -vy
            # The weight depends on the viscosity; with the plain fraction, a cell that
            # is barely touched would already act as a wall.
            slow = self.config.tau - 0.5
            weight = solid * slow / (1.0 - solid + slow)
            drho, ux, uy = self._moments(g)
            geq = self._equilibrium(drho, ux, uy)
            wall = self._equilibrium(drho, 0.0, vy)
            for i in ti.static(range(9)):
                bounced = g[OPPOSITE[i]] + wall[i] - geq[OPPOSITE[i]]
                res[i] = (1.0 - weight) * out[i] + weight * bounced
            if solid >= 1.0:
                res = self._inside_wall(x, y, g, half, vy)
        return res

    @ti.func
    def _covered(self, x, y, half):
        """Whether a cell next to one of the slit band lies inside a wall."""
        inside = x >= self.x0 and x < self.x1
        return inside and (self._solid(x, y) or self._solid_fraction(x, y, half) >= 1.0)

    @ti.func
    def _inside_wall(self, x, y, g, half, vy):
        """Populations that leave a cell inside a wall that moves at ``vy``.

        Those bound for the air are reflected by the moving surface. The others only fill
        the inside with air at rest relative to the wall, for the time when it is uncovered.
        If they followed from the last ones, density would spread inside the wall, which
        would then swallow most of the air that it should displace.
        """
        into = ti.select(2 * y < self.ny, 4, 2)  # direction from the axis into the wall
        side = ti.select(2 * y < self.ny, -1, 1)
        drho = 0.0
        if not self._covered(x, y - side, half):
            drho = 9.0 * g[into] - 3.0 * side * vy
        res = ti.Vector.zero(ti.f32, 9)
        for i in ti.static(range(9)):
            push = 3.0 * W[i] * (1.0 + drho) * C[i][1] * vy
            if self._covered(x + C[i][0], y + C[i][1], half):
                res[i] = W[i] * drho + push
            else:
                res[i] = g[OPPOSITE[i]] + 2.0 * push
        res[0] = W[0] * drho
        return res

    @ti.kernel
    def _record(self, f: ti.template(), t: ti.i32, half: ti.f32):
        flow = 0.0
        for y in range(self.y0, self.y1):
            g = f[self.x1 - 1, y]
            through = g[1] - g[3] + g[5] - g[6] - g[7] + g[8]
            if ti.static(self.moving):
                if self._solid_fraction(self.x1 - 1, y, half) >= 1.0:
                    through = 0.0
            flow += through
        self.flow_history[t] = flow
        for m in ti.static(range(len(self.mics))):
            self.mic_history[m, t] = f[self.mics[m][0], self.mics[m][1]].sum()

    @ti.kernel
    def _max_speed(self, f: ti.template()) -> ti.f32:
        peak = 0.0
        bad = 0
        for x, y in f:
            _, ux, uy = self._moments(f[x, y])
            speed = ti.sqrt(ux * ux + uy * uy)
            if not speed < MAX_LATTICE_SPEED:  # also catches NaN
                bad |= 1
            ti.atomic_max(peak, speed)
        return ti.select(bad > 0, 1e6, peak)

    @ti.kernel
    def _fill_view(self, f: ti.template(), half: ti.f32):
        for x, y in self.view:
            hidden = self._solid(x, y)
            if ti.static(self.moving):
                if x >= self.x0 and x < self.x1:
                    hidden = hidden or self._solid_fraction(x, y, half) > 0.5
            if hidden:
                self.view[x, y] = ti.Vector([float("nan"), float("nan")])
            else:
                xl, xr = ti.max(x - 1, 0), ti.min(x + 1, self.nx - 1)
                yl, yr = ti.max(y - 1, 0), ti.min(y + 1, self.ny - 1)
                drho, _, _ = self._moments(f[x, y])
                _, _, uyl = self._moments(f[xl, y])
                _, _, uyr = self._moments(f[xr, y])
                _, uxl, _ = self._moments(f[x, yl])
                _, uxr, _ = self._moments(f[x, yr])
                self.view[x, y] = ti.Vector(
                    [drho, (uyr - uyl) / (xr - xl) - (uxr - uxl) / (yr - yl)]
                )
