"""World: body metadata plus structure-of-arrays state, addressed by stable ids."""

from collections.abc import Iterable
from dataclasses import replace

import numpy as np

from spacesim.core.belts import MAX_TOTAL_ROCKS, Belt, parent_state
from spacesim.core.bodies import TEST_PARTICLE_KINDS, Body, BodyKind, schwarzschild_radius


class World:
    def __init__(self) -> None:
        self.time: float = 0.0
        self.bodies: list[Body] = []
        self.pos = np.zeros((0, 3), dtype=np.float64)
        self.vel = np.zeros((0, 3), dtype=np.float64)
        self.acc_cache: np.ndarray | None = None
        # (drag acceleration, drag timescale) from the last force evaluation; see perturbations
        self.drag_cache: tuple[np.ndarray, float] | None = None
        self._index: dict[int, int] = {}
        self._next_id = 0
        self.edits: int = 0  # bumped by invalidate(): stepping alone never changes it
        self._arrays: dict[str, np.ndarray] = {}
        self.belts: list[Belt] = []
        self._next_belt_id = 0
        self.pending_notices: list[str] = []  # posted by remove(); Simulation drains them to events

    def __len__(self) -> int:
        return len(self.bodies)

    def add(self, body: Body, pos, vel) -> int:
        body.id = self._next_id
        self._next_id += 1
        self._index[body.id] = len(self.bodies)
        self.bodies.append(body)
        self.pos = np.vstack([self.pos, np.asarray(pos, dtype=np.float64).reshape(1, 3)])
        self.vel = np.vstack([self.vel, np.asarray(vel, dtype=np.float64).reshape(1, 3)])
        self.invalidate()
        return body.id

    def add_many(self, bodies: list[Body], pos, vel) -> list[int]:
        """Add several bodies with one array copy (add() in a loop is quadratic). Returns ids."""
        if not bodies:
            return []
        pos = np.asarray(pos, dtype=np.float64).reshape(len(bodies), 3)
        vel = np.asarray(vel, dtype=np.float64).reshape(len(bodies), 3)
        ids = []
        for body in bodies:
            body.id = self._next_id
            self._next_id += 1
            self._index[body.id] = len(self.bodies)
            self.bodies.append(body)
            ids.append(body.id)
        self.pos = np.vstack([self.pos, pos])
        self.vel = np.vstack([self.vel, vel])
        self.invalidate()
        return ids

    def remove(self, body_id: int) -> Body:
        row = self.index_of(body_id)
        body = self.bodies.pop(row)
        self.pos = np.delete(self.pos, row, axis=0)
        self.vel = np.delete(self.vel, row, axis=0)
        self._index = {b.id: i for i, b in enumerate(self.bodies)}
        for child in self.bodies:
            if child.parent_id == body_id:
                child.parent_id = body.parent_id
        for belt in [b for b in self.belts if body_id in b.parent_ids]:
            self.belts.remove(belt)
            self.pending_notices.append(f"{belt.name}: removed with {body.name}")
        self.invalidate()
        return body

    def add_belt(self, belt: Belt) -> int:
        """Add a belt, assign its id and epoch it to its parent's mu. Returns the belt id."""
        try:
            _, mu = parent_state(self, belt)
        except KeyError as exc:
            raise ValueError(f"belt '{belt.name}': parent {belt.parent} is not in the world") from exc
        if not mu > 0:
            raise ValueError(f"belt '{belt.name}': parent must have mass")
        total = sum(b.count for b in self.belts) + belt.count
        if total > MAX_TOTAL_ROCKS:
            raise ValueError(f"belts total {total:,} rocks; the limit is {MAX_TOTAL_ROCKS:,}")
        belt.id = self._next_belt_id
        self._next_belt_id += 1
        belt.mu = mu
        self.belts.append(belt)
        return belt.id

    def remove_belt(self, belt_id: int) -> Belt:
        for k, belt in enumerate(self.belts):
            if belt.id == belt_id:
                return self.belts.pop(k)
        raise KeyError(belt_id)

    def copy(self, drop: Iterable[int] = (), drop_belts: bool = False) -> "World":
        """Deep copy keeping ids, _next_id and time; omit the `drop` ids in one pass.

        Children of a dropped body are re-parented as remove() does. Belts are copied (with their
        epoch state) unless drop_belts is set or a parent body is dropped; no Notice is posted.
        """
        dropped = set(drop)
        out = World()
        out.time = self.time
        out._next_id = self._next_id
        out._next_belt_id = self._next_belt_id
        if not drop_belts:
            out.belts = [b.clone() for b in self.belts if not dropped.intersection(b.parent_ids)]
        keep = [row for row, b in enumerate(self.bodies) if b.id not in dropped]
        parents = {b.id: b.parent_id for b in self.bodies}
        for row in keep:
            b = self.bodies[row]
            parent = b.parent_id
            while parent in dropped:
                parent = parents[parent]
            out.bodies.append(replace(
                b,
                parent_id=parent,
                engine=replace(b.engine) if b.engine is not None else None,
                maneuvers=list(b.maneuvers),
            ))
        out.pos = self.pos[keep].copy()
        out.vel = self.vel[keep].copy()
        out._index = {b.id: i for i, b in enumerate(out.bodies)}
        return out

    def index_of(self, body_id: int) -> int:
        return self._index[body_id]

    def get(self, body_id: int) -> Body:
        return self.bodies[self.index_of(body_id)]

    def find(self, name: str) -> Body | None:
        return next((b for b in self.bodies if b.name == name), None)

    def children_of(self, body_id: int) -> list[Body]:
        return [b for b in self.bodies if b.parent_id == body_id]

    def descendants(self, body_id: int) -> list[int]:
        """Ids of all bodies below body_id in the parent tree, depth-first."""
        out: list[int] = []
        for child in self.children_of(body_id):
            out.append(child.id)
            out.extend(self.descendants(child.id))
        return out

    def shift_family(self, body_id: int, dr: np.ndarray, dv: np.ndarray) -> None:
        """Add dr/dv to a body and all its descendants, keeping their relative state."""
        rows = [self.index_of(i) for i in (body_id, *self.descendants(body_id))]
        self.pos[rows] += np.asarray(dr, dtype=np.float64)
        self.vel[rows] += np.asarray(dv, dtype=np.float64)
        self.invalidate()

    def set_mass(self, body_id: int, mass: float) -> None:
        body = self.get(body_id)
        body.mass = mass
        if body.kind is BodyKind.BLACK_HOLE:
            body.radius = schwarzschild_radius(mass)
        self.invalidate()

    def invalidate(self) -> None:
        """Drop cached arrays. Call after editing Body fields or pos/vel by hand."""
        self._arrays.clear()
        self.acc_cache = None
        self.drag_cache = None
        self.edits += 1

    def _cached(self, key: str, build) -> np.ndarray:
        if key not in self._arrays:
            self._arrays[key] = build()
        return self._arrays[key]

    def cached(self, key: str, build):
        """A value derived from Body fields, built on first use and dropped by invalidate()."""
        return self._cached(key, build)

    @property
    def mu(self) -> np.ndarray:
        return self._cached("mu", lambda: np.array([b.mu for b in self.bodies], dtype=np.float64))

    @property
    def massive(self) -> np.ndarray:
        return self._cached("massive", lambda: np.array([b.is_massive for b in self.bodies], dtype=bool))

    @property
    def radius(self) -> np.ndarray:
        return self._cached(
            "radius", lambda: np.array([b.radius for b in self.bodies], dtype=np.float64)
        )

    @property
    def j2(self) -> np.ndarray:
        return self._cached("j2", lambda: np.array([b.j2 for b in self.bodies], dtype=np.float64))

    @property
    def pole(self) -> np.ndarray:
        return self._cached(
            "pole", lambda: np.array([b.pole for b in self.bodies], dtype=np.float64).reshape(-1, 3)
        )

    @property
    def atmosphere(self) -> np.ndarray:
        return self._cached("atmosphere", lambda: np.array([b.atmosphere for b in self.bodies], dtype=bool))

    @property
    def drag(self) -> np.ndarray:
        return self._cached("drag", lambda: np.array([b.drag for b in self.bodies], dtype=np.float64))

    @property
    def spin(self) -> np.ndarray:
        """Angular rate in rad/s (0 when the body does not spin)."""
        return self._cached(
            "spin",
            lambda: np.array(
                [2 * np.pi / b.rotation_period if b.rotation_period > 0 else 0.0 for b in self.bodies],
                dtype=np.float64,
            ),
        )

    @property
    def test_particle(self) -> np.ndarray:
        return self._cached(
            "test_particle", lambda: np.array([b.kind in TEST_PARTICLE_KINDS for b in self.bodies], dtype=bool)
        )
