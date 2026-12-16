"""Applying burns and scheduling manoeuvre nodes."""

import math
from bisect import bisect_right
from dataclasses import dataclass

import numpy as np

from spacesim.core.bodies import Body
from spacesim.core.hierarchy import find_primary
from spacesim.core.propulsion import Maneuver, burn_frame, delta_v_remaining, mass_after
from spacesim.core.world import World


@dataclass(frozen=True)
class BurnEvent:
    time: float
    body_id: int
    body_name: str
    wanted: float  # m/s
    applied: float  # m/s
    cut_short: bool
    fallback_frame: bool

    @property
    def text(self) -> str:
        if self.cut_short:
            s = (
                f"{self.body_name}: burn cut short: out of propellant "
                f"({self.applied:.1f} of {self.wanted:.1f} m/s)"
            )
        else:
            s = f"{self.body_name}: burn {self.applied:.1f} m/s"
        if self.fallback_frame:
            s += " (direction undefined, used a fallback frame)"
        return s


def apply_burn(world: World, body_id: int, prograde: float, normal: float, radial: float) -> BurnEvent:
    """Apply an impulsive burn in the body's burn frame, limited by its propellant."""
    if not all(math.isfinite(c) for c in (prograde, normal, radial)):
        raise ValueError("burn components must be finite numbers")
    body = world.get(body_id)
    row = world.index_of(body_id)
    wanted = math.sqrt(prograde**2 + normal**2 + radial**2)
    primary = find_primary(world, body_id)
    if primary is None:
        r_rel, v_rel = world.pos[row].copy(), world.vel[row].copy()
    else:
        prow = world.index_of(primary)
        r_rel = world.pos[row] - world.pos[prow]
        v_rel = world.vel[row] - world.vel[prow]
    frame, fallback = burn_frame(r_rel, v_rel)

    available = delta_v_remaining(body.mass, body.engine)
    applied = min(wanted, available)
    if applied <= 0.0:
        return BurnEvent(world.time, body_id, body.name, wanted, 0.0, wanted > 0.0, fallback)
    scale = applied / wanted
    dv_vec = scale * (prograde * frame[0] + normal * frame[1] + radial * frame[2])
    world.shift_family(body_id, np.zeros(3), dv_vec)

    cut_short = applied < wanted
    new_mass = mass_after(body.mass, body.engine.isp, applied)
    if cut_short:
        body.engine.propellant = 0.0
    else:
        body.engine.propellant = max(0.0, body.engine.propellant - (body.mass - new_mass))
    world.set_mass(body_id, new_mass)
    return BurnEvent(world.time, body_id, body.name, wanted, applied, cut_short, fallback)


def schedule(body: Body, m: Maneuver) -> int:
    """Insert m into body.maneuvers by time (after equal times); return its index."""
    index = bisect_right([n.time for n in body.maneuvers], m.time)
    body.maneuvers.insert(index, m)
    return index
