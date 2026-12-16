"""World: body metadata plus structure-of-arrays state, addressed by stable ids."""

import numpy as np

from spacesim.core.bodies import Body, BodyKind, schwarzschild_radius


class World:
    def __init__(self) -> None:
        self.time: float = 0.0
        self.bodies: list[Body] = []
        self.pos = np.zeros((0, 3), dtype=np.float64)
        self.vel = np.zeros((0, 3), dtype=np.float64)
        self.acc_cache: np.ndarray | None = None
        self._index: dict[int, int] = {}
        self._next_id = 0
        self._arrays: dict[str, np.ndarray] = {}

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

    def remove(self, body_id: int) -> Body:
        row = self.index_of(body_id)
        body = self.bodies.pop(row)
        self.pos = np.delete(self.pos, row, axis=0)
        self.vel = np.delete(self.vel, row, axis=0)
        self._index = {b.id: i for i, b in enumerate(self.bodies)}
        for child in self.bodies:
            if child.parent_id == body_id:
                child.parent_id = body.parent_id
        self.invalidate()
        return body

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

    def _cached(self, key: str, build) -> np.ndarray:
        if key not in self._arrays:
            self._arrays[key] = build()
        return self._arrays[key]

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
