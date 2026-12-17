"""Simulation clock: decouples simulated time from real (frame) time via capped substeps."""

import math
import time
from collections.abc import Callable

import numpy as np

from spacesim.core.belts import sync_belt_mu
from spacesim.core.collisions import resolve_collisions
from spacesim.core.events import Event, Notice
from spacesim.core.integrators import leapfrog
from spacesim.core.maneuvers import apply_burn
from spacesim.core.perturbations import drag_timescale, j2_potential_energy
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


def drain_notices(sim: "Simulation") -> None:
    """Move the world's pending notice texts into sim.events as Notices."""
    world = sim.world
    sim.events.extend(Notice(world.time, text) for text in world.pending_notices)
    world.pending_notices.clear()


class Simulation:
    def __init__(
        self,
        world: World,
        max_dt: float = 10.0,
        max_substeps: int = 500,
        softening: float = 0.0,
        eta: float = 0.05,
        pause_before_burn: bool = False,
        perturbations: bool = True,
    ) -> None:
        if not max_dt > 0:
            raise ValueError(f"max_dt must be > 0, got {max_dt}")
        if max_substeps < 1:
            raise ValueError(f"max_substeps must be >= 1, got {max_substeps}")
        self.world = world
        self._perturbations = perturbations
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
        self._burn_pause_hit = False  # stopped before a burn; the next run_until fires it first

    @property
    def perturbations(self) -> bool:
        return self._perturbations

    @perturbations.setter
    def perturbations(self, value: bool) -> None:
        value = bool(value)
        if value != self._perturbations:
            self._perturbations = value
            self.world.invalidate()  # cached accelerations include (or lack) the perturbations

    def step(self, dt: float) -> None:
        leapfrog(self.world, dt, self.softening, self._perturbations)
        self.world.time += dt
        self.events.extend(resolve_collisions(self.world, burnup=self._perturbations))
        sync_belt_mu(self.world)
        drain_notices(self)

    def next_dt(self, remaining: float) -> float:
        """Substep length: max_dt normally; during close encounters eta times the dynamical time.

        In encounters the step is made time-symmetric, dt = eta * (t(x_n) + t(x_n+1)) / 2, found
        with two trial steps that are then rolled back. Without this, variable-step leapfrog
        loses energy in every flyby (Hut, Makino & McMillan 1995).
        """
        w = self.world
        t0 = encounter_timescale(w)
        dt = self.eta * t0
        cap = 0.1 * drag_timescale(w) if self._perturbations else math.inf
        if cap < dt:
            dt = cap  # the drag cap binds: it does not depend on the encounter, so no trials
        elif dt < self.max_dt:
            pos, vel, acc, drag = w.pos.copy(), w.vel.copy(), w.acc_cache, w.drag_cache
            for _ in range(2):
                leapfrog(w, min(dt, remaining), self.softening, self._perturbations)
                t1 = encounter_timescale(w)
                w.pos, w.vel, w.acc_cache, w.drag_cache = pos.copy(), vel.copy(), acc, drag
                dt = min(self.eta * 0.5 * (t0 + t1), cap)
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
        t0 = self.world.time
        n = self.run_until(t0 + want, self.max_substeps, wall_budget)
        remaining = t0 + want - self.world.time
        self.warp_limited = remaining > want * 1e-9 and not self._burn_pause_hit
        self.effective_warp = (want - max(remaining, 0.0)) / real_seconds
        return n

    def next_node_time(self) -> float:
        """Time of the earliest manoeuvre node on any body; inf if there are none."""
        return min((b.maneuvers[0].time for b in self.world.bodies if b.maneuvers), default=math.inf)

    def _fire_due(self) -> bool:
        """Fire every node with time <= world.time, ordered by (time, body row, list order).

        Returns True instead of firing when pause_before_burn stops the run here.
        """
        w = self.world
        resuming, self._burn_pause_hit = self._burn_pause_hit, False
        while True:
            due = [
                (b.maneuvers[0].time, row)
                for row, b in enumerate(w.bodies)
                if b.maneuvers and b.maneuvers[0].time <= w.time
            ]
            if not due:
                return False
            if self.pause_before_burn and not resuming:
                self.paused = True
                self._burn_pause_hit = True
                return True
            body = w.bodies[min(due)[1]]
            m = body.maneuvers.pop(0)
            self.events.append(apply_burn(w, body.id, m.prograde, m.normal, m.radial))

    def run_until(
        self,
        t_end: float,
        max_steps: int,
        wall_budget: float | None = None,
        on_step: Callable[[], None] | None = None,
    ) -> int:
        """Step until world.time == t_end, max_steps or wall_budget; return the steps taken.

        Manoeuvre nodes fire exactly at their time: a step is clamped to land on the next node
        (overriding next_dt's minimum step), and due nodes fire before the next step. With
        pause_before_burn the run stops at the node time, before firing, and sets paused.
        """
        w = self.world
        started = time.perf_counter()
        tol = max(t_end - w.time, 0.0) * 1e-12
        n = 0
        if self._fire_due():
            return n
        while t_end - w.time > tol and n < max_steps:
            remaining = t_end - w.time
            dt = self.next_dt(remaining)
            node_t = self.next_node_time()
            clamped = False
            if node_t - w.time <= dt:
                if node_t - w.time <= 4 * math.ulp(max(1.0, abs(w.time))):
                    w.time = node_t  # never take a zero-length step: fire instead
                    if self._fire_due():
                        return n
                    continue
                dt, clamped = node_t - w.time, True
            self.step(dt)
            n += 1
            if clamped:
                w.time = node_t
                if self._fire_due():
                    return n
            if on_step is not None:
                on_step()
            if wall_budget is not None and time.perf_counter() - started >= wall_budget:
                break
        if 0.0 < t_end - w.time <= tol:
            w.time = t_end
        return n

    def total_energy(self) -> float:
        """Kinetic + pairwise potential energy of the massive bodies (test particles excluded).

        With perturbations on, the J2 potential is included; drag is not conserved and is not.
        """
        w = self.world
        massive = w.massive
        m = np.array([b.mass for b in w.bodies])[massive]
        pos, vel = w.pos[massive], w.vel[massive]
        kinetic = 0.5 * float(np.sum(m * np.einsum("ij,ij->i", vel, vel)))
        potential = 0.0
        for i in range(len(m)):
            r = np.linalg.norm(pos[i + 1 :] - pos[i], axis=1)
            potential -= G * m[i] * float(np.sum(m[i + 1 :] / r))
        if self._perturbations:
            potential += j2_potential_energy(w)
        return kinetic + potential
