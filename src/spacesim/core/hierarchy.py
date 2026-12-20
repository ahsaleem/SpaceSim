"""Who orbits whom: sphere-of-influence (SOI) based primary detection."""

import math

import numpy as np

from spacesim.core.bodies import Body, BodyKind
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


# A companion counts as the other half of a binary only if it is a comparable body of the same
# family: Sun and Earth are not a binary, nor are Jupiter and Io, but Pluto and Charon are.
BINARY_MIN_MASS_RATIO = 0.1
CIRCUMBINARY_FACTOR = 3.0
_FAMILY = {
    BodyKind.STAR: "star",
    BodyKind.BLACK_HOLE: "black_hole",
    BodyKind.PLANET: "planetary",
    BodyKind.MOON: "planetary",
}


def _pair_compatible(a: Body, b: Body) -> bool:
    fa, fb = _FAMILY.get(a.kind), _FAMILY.get(b.kind)
    if fa is None or fa != fb or not (a.is_massive and b.is_massive):
        return False
    return min(a.mass, b.mass) >= BINARY_MIN_MASS_RATIO * max(a.mass, b.mass)


def tight_binaries(world: World) -> list[tuple[int, int]]:
    """Pairs (heavier_id, lighter_id) of comparable massive bodies where one is the other's primary.

    Ties in mass go to the lower id. Each pair appears once, in body order.
    """
    pairs: list[tuple[int, int]] = []
    seen: set[frozenset[int]] = set()
    for body in world.bodies:
        if not body.is_massive:
            continue
        other_id = find_primary(world, body.id)
        if other_id is None:
            continue
        other = world.get(other_id)
        key = frozenset((body.id, other_id))
        if key in seen or not _pair_compatible(body, other):
            continue
        seen.add(key)
        first, second = sorted((body, other), key=lambda b: (-b.mass, b.id))
        pairs.append((first.id, second.id))
    return pairs


def _companion_row(world: World, i: int, j: int) -> int | None:
    """Row of the massive companion Q that makes body i circumbinary about its primary j, if any."""
    candidates = world.massive.copy()
    candidates[[i, j]] = False
    if not candidates.any():
        return None
    mu = world.mu
    distance = np.linalg.norm(world.pos - world.pos[j], axis=1)
    reach = float(np.linalg.norm(world.pos[i] - world.pos[j]))
    ratio = BINARY_MIN_MASS_RATIO
    candidates &= (CIRCUMBINARY_FACTOR * distance < reach) & (mu >= ratio * mu[j]) & (mu * ratio <= mu[j])
    rows = np.flatnonzero(candidates)
    if len(rows) == 0:
        return None
    primary = world.bodies[j]
    primary_of_primary = None
    looked_up = False
    for row in rows[np.argsort(distance[rows])]:
        q = world.bodies[int(row)]
        if not _pair_compatible(primary, q):
            continue
        if find_primary(world, q.id) == primary.id:
            return int(row)
        if not looked_up:
            primary_of_primary, looked_up = find_primary(world, primary.id), True
        if primary_of_primary == q.id:
            return int(row)
    return None


def circumbinary_pair(world: World, body_id: int) -> tuple[int, int] | None:
    """(primary_id, companion_id) when the body orbits a tight binary's barycentre, else None.

    The same rule orbit_reference uses to pick a barycentric centre.
    """
    primary_id = find_primary(world, body_id)
    if primary_id is None:
        return None
    q = _companion_row(world, world.index_of(body_id), world.index_of(primary_id))
    return None if q is None else (primary_id, world.bodies[q].id)


def orbit_reference(
    world: World, body_id: int, circumbinary: bool = True
) -> tuple[np.ndarray, np.ndarray, float, int] | None:
    """(centre_pos, centre_vel, mu, primary_id) of the body's orbit, or None without a primary.

    Normally the centre is the primary. A body well outside a tight binary (farther than 3x the
    pair's separation from its primary) orbits the pair's barycentre, with mu summed over the pair
    and the body. primary_id is always find_primary's answer. circumbinary=False forces the plain
    primary-relative reference.
    """
    primary_id = find_primary(world, body_id)
    if primary_id is None:
        return None
    i, j = world.index_of(body_id), world.index_of(primary_id)
    if circumbinary:
        q = _companion_row(world, i, j)
        if q is not None:
            mj, mq = world.bodies[j].mass, world.bodies[q].mass
            total = mj + mq
            centre_pos = (mj * world.pos[j] + mq * world.pos[q]) / total
            centre_vel = (mj * world.vel[j] + mq * world.vel[q]) / total
            return centre_pos, centre_vel, G * (total + world.bodies[i].mass), primary_id
    mu = G * (world.bodies[i].mass + world.bodies[j].mass)
    return world.pos[j], world.vel[j], mu, primary_id


def osculating_elements(
    world: World, body_id: int, circumbinary: bool = True
) -> tuple[int, OrbitalElements] | None:
    """(primary_id, elements), or None if the body has no primary.

    The elements are relative to orbit_reference's centre: the primary, or the barycentre of a tight
    binary for a body orbiting both stars. circumbinary=False keeps them primary-relative.
    """
    ref = orbit_reference(world, body_id, circumbinary)
    if ref is None:
        return None
    centre_pos, centre_vel, mu, primary_id = ref
    i = world.index_of(body_id)
    return primary_id, state_to_elements(mu, world.pos[i] - centre_pos, world.vel[i] - centre_vel)
