"""Simulation clock: decouples simulated time from real (frame) time via capped substeps."""

import time

import numpy as np

from spacesim.core.collisions import resolve_collisions
from spacesim.core.events import Event
from spacesim.core.integrators import leapfrog
from spacesim.core.units import G
from spacesim.core.world import World

MAX_FRAME_SECONDS = 0.25  # ignore hitches (window drags, breakpoints) longer than this


def encounter_timescale(world: World) -> float:
    """Shortest dynamical time sqrt(r^3 / mu) over (any body, massive body) pairs; inf if none."""
    massive = world.massive
    if not massive.any() or len(world) < 2:
        return float("inf")
    src = np.flatnonzero(massive)
    d = world.pos[src][None, :, :] - world.pos[:, None, :]
    r = np.linalg.norm(d, axis=2)  # (N, M)
    mu = world.mu
    mu_pair = mu[src][None, :] + np.where(massive, mu, 0.0)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.sqrt(r**3 / mu_pair)
    t[r == 0] = np.inf  # self-pairs
    return float(t.min())


class Simulation:
    def __init__(
        self,
        world: World,
        max_dt: float = 10.0,
        max_substeps: int = 500,
        softening: float = 0.0,
        eta: float = 0.05,
        pause_before_burn: bool = False,
    ) -> None:
        if not max_dt > 0:
            raise ValueError(f"max_dt must be > 0, got {max_dt}")
        if max_substeps < 1:
            raise ValueError(f"max_substeps must be >= 1, got {max_substeps}")
        self.world = world
        self.max_dt = max_dt
        self.max_substeps = max_substeps
        self.softening = softening
        self.eta = eta  # substep <= eta * encounter timescale: resolves close flybys
        self.time_warp: float = 1.0
        self.paused: bool = False
        self.pause_before_burn: bool = pause_before_burn
        self.events: list[Event] = []
        self.warp_limited: bool = False
        self.effective_warp: float = 0.0

    def step(self, dt: float) -> None:
        leapfrog(self.world, dt, self.softening)
        self.world.time += dt
        self.events.extend(resolve_collisions(self.world))

    def next_dt(self, remaining: float) -> float:
        """Substep length: max_dt normally; during close encounters eta times the dynamical time.

        In encounters the step is made time-symmetric, dt = eta * (t(x_n) + t(x_n+1)) / 2, found
        with two trial steps that are then rolled back. Without this, variable-step leapfrog
        loses energy in every flyby (Hut, Makino & McMillan 1995).
        """
        w = self.world
        t0 = encounter_timescale(w)
        dt = self.eta * t0
        if dt < self.max_dt:
            pos, vel, acc = w.pos.copy(), w.vel.copy(), w.acc_cache
            for _ in range(2):
                leapfrog(w, min(dt, remaining), self.softening)
                t1 = encounter_timescale(w)
                w.pos, w.vel, w.acc_cache = pos.copy(), vel.copy(), acc
                dt = self.eta * 0.5 * (t0 + t1)
        return max(min(self.max_dt, dt, remaining), self.max_dt * 1e-6)

    def advance(self, real_seconds: float, wall_budget: float | None = None) -> int:
        """Advance by real_seconds * time_warp of sim time; return the number of substeps.

        Substeps are at most max_dt, and shorter during close encounters. If the request needs
        more than max_substeps steps (or more than wall_budget seconds of CPU), the simulation
        falls behind the requested warp and sets warp_limited, rather than taking large,
        inaccurate steps.
        """
        real_seconds = min(max(real_seconds, 0.0), MAX_FRAME_SECONDS)
        self.warp_limited = False
        want = real_seconds * self.time_warp
        if self.paused or want <= 0.0:
            self.effective_warp = 0.0
            return 0
        started = time.perf_counter()
        remaining, n = want, 0
        while remaining > want * 1e-12 and n < self.max_substeps:
            dt = self.next_dt(remaining)
            self.step(dt)
            remaining -= dt
            n += 1
            if wall_budget is not None and time.perf_counter() - started >= wall_budget:
                break
        self.warp_limited = remaining > want * 1e-9
        self.effective_warp = (want - max(remaining, 0.0)) / real_seconds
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
