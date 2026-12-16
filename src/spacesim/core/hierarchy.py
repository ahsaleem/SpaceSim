"""Who orbits whom: sphere-of-influence (SOI) based primary detection."""

import math

import numpy as np

from spacesim.core.kepler import OrbitalElements, state_to_elements
from spacesim.core.units import G
from spacesim.core.world import World


def soi_radius(world: World, body_id: int) -> float:
    """Laplace SOI, r * (m / M)^(2/5), relative to the body's declared parent."""
    body = world.get(body_id)
    if body.parent_id is None:
        return math.inf
    parent = world.get(body.parent_id)
    if parent.mass <= 0:
        return math.inf
    d = np.linalg.norm(world.pos[world.index_of(body_id)] - world.pos[world.index_of(parent.id)])
    return float(d) * (body.mass / parent.mass) ** 0.4


def find_primary(world: World, body_id: int) -> int | None:
    """The massive body with the smallest SOI that contains this body, or None."""
    here = world.pos[world.index_of(body_id)]
    best_id, best_soi = None, math.inf
    for row, candidate in enumerate(world.bodies):
        if candidate.id == body_id or not candidate.is_massive:
            continue
        soi = soi_radius(world, candidate.id)
        if np.linalg.norm(here - world.pos[row]) < soi and (best_id is None or soi < best_soi):
            best_id, best_soi = candidate.id, soi
    return best_id


def osculating_elements(world: World, body_id: int) -> tuple[int, OrbitalElements] | None:
    """(primary_id, elements relative to the primary), or None if the body has no primary."""
    primary_id = find_primary(world, body_id)
    if primary_id is None:
        return None
    i, j = world.index_of(body_id), world.index_of(primary_id)
    mu = G * (world.bodies[i].mass + world.bodies[j].mass)
    return primary_id, state_to_elements(mu, world.pos[i] - world.pos[j], world.vel[i] - world.vel[j])
