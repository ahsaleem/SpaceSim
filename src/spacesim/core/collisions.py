"""Collisions: overlapping bodies merge (massive) or are destroyed (test particles)."""

from dataclasses import dataclass, replace

import numpy as np

from spacesim.core.belts import reparent_belts
from spacesim.core.bodies import Body, BodyKind
from spacesim.core.perturbations import BURNUP_ALTITUDE
from spacesim.core.world import World


@dataclass(frozen=True)
class CollisionEvent:
    time: float
    absorber_id: int
    absorbed_id: int
    absorber_name: str
    absorbed_name: str

    @property
    def text(self) -> str:
        return f"{self.absorbed_name} collided with {self.absorber_name}"


def _reach(world: World, burnup: bool) -> np.ndarray:
    """(N, M) touching distance between each body and each massive body."""
    radius = world.radius
    source_rows = np.flatnonzero(world.massive)
    reach = radius[:, None] + radius[source_rows][None, :]
    if burnup:
        air = world.atmosphere[source_rows] & (radius[source_rows] > 0)
        reach = reach + BURNUP_ALTITUDE * (world.test_particle[:, None] & air[None, :])
    return reach


def _overlapping_pairs(world: World, burnup: bool) -> list[tuple[float, int, int]]:
    """(distance, id_a, id_b) for each overlapping pair with at least one massive body.

    With burnup, a test particle touches an atmosphere body BURNUP_ALTITUDE above its surface.
    """
    massive = world.massive
    if not massive.any():
        return []
    source_rows = np.flatnonzero(massive)
    d = world.pos[source_rows][None, :, :] - world.pos[:, None, :]
    dist = np.linalg.norm(d, axis=2)  # (N, M)
    touching = dist < world.cached(f"collision_reach_{burnup}", lambda: _reach(world, burnup))
    pairs: dict[frozenset[int], tuple[float, int, int]] = {}
    for row, col in zip(*np.nonzero(touching), strict=True):
        a, b = world.bodies[row].id, world.bodies[source_rows[col]].id
        if a != b:
            pairs.setdefault(frozenset((a, b)), (float(dist[row, col]), a, b))
    return sorted(pairs.values())


def _fit_rings(body: Body) -> None:
    """Keep rings outside a body that grew: push their inner edge out, or drop rings swallowed whole."""
    rings = body.rings
    if rings is None or rings.inner >= body.radius:
        return
    body.rings = replace(rings, inner=body.radius) if body.radius < rings.outer else None


def resolve_collisions(world: World, burnup: bool = False) -> list[CollisionEvent]:
    """Merge or destroy overlapping bodies. With burnup (perturbations on), test particles
    below BURNUP_ALTITUDE over an atmosphere body are destroyed as if they hit its surface."""
    events: list[CollisionEvent] = []
    gone: set[int] = set()
    for _, a_id, b_id in _overlapping_pairs(world, burnup):
        if a_id in gone or b_id in gone:
            continue
        a, b = world.get(a_id), world.get(b_id)
        if a.is_massive and (not b.is_massive or a.mass >= b.mass):
            absorber, absorbed = a, b
        else:
            absorber, absorbed = b, a
        if absorbed.is_massive:
            i, j = world.index_of(absorber.id), world.index_of(absorbed.id)
            m1, m2 = absorber.mass, absorbed.mass
            total = m1 + m2
            world.pos[i] = (m1 * world.pos[i] + m2 * world.pos[j]) / total
            world.vel[i] = (m1 * world.vel[i] + m2 * world.vel[j]) / total
            if absorber.kind is not BodyKind.BLACK_HOLE:
                absorber.radius = (absorber.radius**3 + absorbed.radius**3) ** (1 / 3)
                _fit_rings(absorber)
            world.set_mass(absorber.id, total)
        for child in world.children_of(absorbed.id):
            if child.id != absorber.id:
                child.parent_id = absorber.id  # moons of a swallowed planet now orbit the absorber
        reparent_belts(world, absorbed.id, absorber.id)  # before remove() would drop them
        world.remove(absorbed.id)
        gone.add(absorbed.id)
        events.append(
            CollisionEvent(world.time, absorber.id, absorbed.id, absorber.name, absorbed.name)
        )
    return events
