"""Simulation clock: decouples simulated time from real (frame) time via capped substeps."""

import math

import numpy as np

from spacesim.core.collisions import CollisionEvent, resolve_collisions
from spacesim.core.integrators import leapfrog
from spacesim.core.units import G
from spacesim.core.world import World

MAX_FRAME_SECONDS = 0.25  # ignore hitches (window drags, breakpoints) longer than this


class Simulation:
    def __init__(
        self,
        world: World,
        max_dt: float = 10.0,
        max_substeps: int = 500,
        softening: float = 0.0,
    ) -> None:
        self.world = world
        self.max_dt = max_dt
        self.max_substeps = max_substeps
        self.softening = softening
        self.time_warp: float = 1.0
        self.paused: bool = False
        self.events: list[CollisionEvent] = []
        self.warp_limited: bool = False
        self.effective_warp: float = 0.0

    def step(self, dt: float) -> None:
        leapfrog(self.world, dt, self.softening)
        self.world.time += dt
        self.events.extend(resolve_collisions(self.world))

    def advance(self, real_seconds: float) -> int:
        """Advance by real_seconds * time_warp of sim time, in at most max_substeps steps.

        If that would need more steps, run max_substeps steps of max_dt (falling behind the
        requested warp) and set warp_limited, rather than taking large inaccurate steps.
        """
        real_seconds = min(max(real_seconds, 0.0), MAX_FRAME_SECONDS)
        self.warp_limited = False
        if self.paused or real_seconds == 0.0:
            self.effective_warp = 0.0
            return 0
        want = real_seconds * self.time_warp
        n = math.ceil(want / self.max_dt)
        if n <= self.max_substeps:
            dt = want / n
        else:
            n, dt = self.max_substeps, self.max_dt
            self.warp_limited = True
        for _ in range(n):
            self.step(dt)
        self.effective_warp = n * dt / real_seconds
        return n

    def total_energy(self) -> float:
        """Kinetic + pairwise potential energy of the massive bodies (test particles excluded)."""
        w = self.world
        massive = w.massive
        m = np.array([b.mass for b in w.bodies])[massive]
        pos, vel = w.pos[massive], w.vel[massive]
        kinetic = 0.5 * float(np.sum(m * np.einsum("ij,ij->i", vel, vel)))
        potential = 0.0
        for i in range(len(m)):
            r = np.linalg.norm(pos[i + 1 :] - pos[i], axis=1)
            potential -= G * m[i] * float(np.sum(m[i + 1 :] / r))
        return kinetic + potential
