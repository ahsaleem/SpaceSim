"""Parent-relative position trails: fixed-capacity ring buffers, pure NumPy (no GL)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from spacesim.core.hierarchy import osculating_elements
from spacesim.core.units import G
from spacesim.core.world import World

OPEN_ORBIT_INTERVAL = 600.0  # s between samples when there is no closed orbit


@dataclass
class _Ring:
    capacity: int
    parent_id: int | None
    interval: float
    buf: np.ndarray = field(init=False)
    head: int = 0  # next write slot
    count: int = 0
    last_t: float = -np.inf

    def __post_init__(self) -> None:
        self.buf = np.zeros((self.capacity, 3))

    def push(self, p: np.ndarray, t: float) -> None:
        self.buf[self.head] = p
        self.head = (self.head + 1) % self.capacity
        self.count = min(self.count + 1, self.capacity)
        self.last_t = t

    def ordered(self) -> np.ndarray:
        if self.count < self.capacity:
            return self.buf[: self.count].copy()
        return np.roll(self.buf, -self.head, axis=0)


class Trails:
    def __init__(self, capacity: int = 400) -> None:
        self.capacity = capacity
        self._rings: dict[int, _Ring] = {}

    def _interval(self, world: World, body_id: int) -> float:
        osc = osculating_elements(world, body_id)
        if osc is None:
            return OPEN_ORBIT_INTERVAL
        primary_id, el = osc
        if el.is_open:
            return OPEN_ORBIT_INTERVAL
        mu = G * (world.get(body_id).mass + world.get(primary_id).mass)
        period = el.period(mu)
        if not np.isfinite(period) or period <= 0.0:
            return OPEN_ORBIT_INTERVAL
        return period / self.capacity

    def record(self, world: World) -> None:
        live = {b.id for b in world.bodies}
        for gone in self._rings.keys() - live:
            del self._rings[gone]
        for i, body in enumerate(world.bodies):
            ring = self._rings.get(body.id)
            if ring is None or ring.parent_id != body.parent_id:
                ring = _Ring(self.capacity, body.parent_id, self._interval(world, body.id))
                self._rings[body.id] = ring
            if world.time - ring.last_t < ring.interval:
                continue
            pos = world.pos[i]
            if body.parent_id is not None and body.parent_id in live:
                pos = pos - world.pos[world.index_of(body.parent_id)]
            ring.push(pos, world.time)

    def points(self, body_id: int) -> np.ndarray:
        ring = self._rings.get(body_id)
        if ring is None:
            return np.zeros((0, 3))
        return ring.ordered()

    def interval(self, body_id: int) -> float:
        """Sampling interval in seconds (raises KeyError for an unknown body)."""
        return self._rings[body_id].interval

    def forget(self, body_id: int) -> None:
        self._rings.pop(body_id, None)
