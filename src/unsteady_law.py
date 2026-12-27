"""Flow and pressures between moving lips, with the inertia of the air and the air they displace.

This extends the steady law of ``valve_model`` without a new coefficient. Along each edge,
with the flow q per unit breadth, the gap h and the momentum flux M = q^2 / s, where s is
the narrowest gap that the jet has passed::

    dq/dx = -dh/dt
    -dp/dx = rho / h (dq/dt + dM/dx) + 12 mu q / h^3

At the entry, and where the gap narrows, the pressure drops by (1 + K) times the gain of
kinetic energy, as in the steady law; behind the lips it is ambient. Lips at rest give the
steady law exactly. The gaps must stay open: the pressure between flat faces that part from
contact depends on how closely they had met.
"""

import math

import numpy as np

from aperture_model import AIR_DENSITY, AIR_VISCOSITY, ENTRY_LOSS
from valve_model import ValveConfig


def unsteady_response(
    config: ValveConfig, gap1: np.ndarray, gap2: np.ndarray, pressure: np.ndarray, dt: float
) -> dict:
    """Return the flow and the pressures on the lips for given gaps.

    Args:
        config: Dimensions of the slit and viscosity of the gas.
        gap1: Gap at the upstream edge at every step in m.
        gap2: Gap at the downstream edge in m.
        pressure: Pressure upstream of the slit in Pa.
        dt: Time step in s.

    Returns:
        The ``flow`` at the outlet in m^3/s and the mean pressures ``p1`` and ``p2`` on the
        edges in Pa, as from ``steady_response``.
    """
    if min(gap1.min(), gap2.min()) <= 0.0:
        raise ValueError("the lips must not touch")
    c = config.derived()
    d1, d2 = c["d1"], c["d2"]
    rho, friction = AIR_DENSITY, 12.0 * AIR_DENSITY * AIR_VISCOSITY * config.viscosity_ratio
    entry = 0.5 * rho * (1.0 + ENTRY_LOSS)
    v1, v2 = np.gradient(gap1, dt), np.gradient(gap2, dt)
    a1, a2 = np.gradient(v1, dt), np.gradient(v2, dt)
    narrow = np.minimum(gap1, gap2)

    # With q0 the flow into edge 1, the slope of the pressure is r + s x + (m + n x) q0 + l q0'.
    l1, l2 = rho / gap1, rho / gap2
    m1 = -2.0 * l1 * v1 / gap1 + friction / gap1**3
    m2 = -2.0 * l2 * v2 / narrow + friction / gap2**3
    lost = v1 * d1  # flow that has filled the opening edge 1
    r2 = -l2 * a1 * d1 - m2 * lost
    s1, s2 = -l1 * a1 - m1 * v1, -l2 * a2 - m2 * v2

    # Drop from upstream to ambient: square q0^2 + linear q0 + rest + mass q0' = pressure.
    mass = l1 * d1 + l2 * d2
    narrows = gap2 < gap1
    gain = np.where(narrows, entry / gap2**2, 0.0)  # at the step between the edges
    back = np.where(narrows, entry / gap1**2, 0.0)
    square = entry / gap1**2 + gain - back
    linear = m1 * d1 + m2 * d2 - 2.0 * lost * (gain - back)
    rest = 0.5 * s1 * d1**2 + r2 * d2 + 0.5 * s2 * d2**2 + lost**2 * (gain - back)

    entering = _integrate(mass, square, linear, rest, pressure, dt)
    change = (pressure - square * entering**2 - linear * entering - rest) / mass
    # Mean over an edge of the pressure lost since its start, or left until its end.
    first = 0.5 * d1 * (m1 * entering + l1 * change) + s1 * d1**2 / 6.0
    second = 0.5 * d2 * (r2 + m2 * entering + l2 * change) + s2 * d2**2 / 3.0
    return {
        "flow": (entering - lost - v2 * d2) * c["w"],
        "p1": pressure - entry * (entering / gap1) ** 2 - first,
        "p2": second,
    }


def _integrate(mass, square, linear, rest, pressure, dt) -> np.ndarray:
    """Solve mass q' + square q |q| + linear q + rest = pressure with implicit steps."""
    rows = zip(*(x.tolist() for x in (mass / dt, square, linear, pressure - rest)), strict=True)
    result, q = np.empty(len(mass)), 0.0
    for k, (inertia, a, b, drive) in enumerate(rows):
        b, drive = b + inertia, drive + inertia * q
        # The drive decides the direction; b is positive for steps that resolve the motion.
        q = 2.0 * abs(drive) / (b + math.sqrt(b * b + 4.0 * a * abs(drive)))
        q = math.copysign(q, drive)
        result[k] = q
    return result
