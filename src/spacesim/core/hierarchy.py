"""Who orbits whom: sphere-of-influence (SOI) based primary detection."""

import math

import numpy as np

from spacesim.core.kepler import OrbitalElements, state_to_elements
from spacesim.core.units import G
from spacesim.core.world import World


def soi_radius(world: World, body_id: int) -> float:
    """Laplace SOI, r * (m / M)^(2/5), relative to the body's declared parent.

    Infinite for roots: no parent, a massless parent, or a body at least as heavy as its parent
    (the formula only holds for m << M).
    """
    body = world.get(body_id)
    if body.parent_id is None:
        return math.inf
    parent = world.get(body.parent_id)
    if parent.mass <= 0 or body.mass >= parent.mass:
        return math.inf
    d = np.linalg.norm(world.pos[world.index_of(body_id)] - world.pos[world.index_of(parent.id)])
    return float(d) * (body.mass / parent.mass) ** 0.4


def find_primary(world: World, body_id: int) -> int | None:
    """The body this one orbits, or None.

    Massive roots (infinite SOI, e.g. a star, or a black hole heavier than its parent) orbit
    nothing. Otherwise: the massive body with the smallest finite SOI containing this body; failing
    that, the root that pulls on it hardest (mu / r^2).
    """
    body = world.get(body_id)
    if body.is_massive and soi_radius(world, body_id) == math.inf:
        return None
    here = world.pos[world.index_of(body_id)]
    best_id, best_soi = None, math.inf
    root_id, root_pull = None, -1.0
    for row, candidate in enumerate(world.bodies):
        if candidate.id == body_id or not candidate.is_massive:
            continue
        soi = soi_radius(world, candidate.id)
        distance = float(np.linalg.norm(here - world.pos[row]))
        if soi == math.inf:
            pull = candidate.mu / distance**2 if distance > 0 else math.inf
            if pull > root_pull:
                root_id, root_pull = candidate.id, pull
        elif distance < soi < best_soi:
            best_id, best_soi = candidate.id, soi
    return best_id if best_id is not None else root_id


def osculating_elements(world: World, body_id: int) -> tuple[int, OrbitalElements] | None:
    """(primary_id, elements relative to the primary), or None if the body has no primary."""
    primary_id = find_primary(world, body_id)
    if primary_id is None:
        return None
    i, j = world.index_of(body_id), world.index_of(primary_id)
    mu = G * (world.bodies[i].mass + world.bodies[j].mass)
    return primary_id, state_to_elements(mu, world.pos[i] - world.pos[j], world.vel[i] - world.vel[j])
