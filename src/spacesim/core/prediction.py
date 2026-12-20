"""Incremental trajectory prediction: an ordinary Simulation run ahead on a copy of the world.

Burns fire through the same Simulation.run_until as the live sim, so prediction and reality
agree. The work is split into wall-clock slices (advance) so a caller can spread it over frames.
"""

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from spacesim.core.collisions import CollisionEvent
from spacesim.core.hierarchy import find_primary, orbit_reference, osculating_elements
from spacesim.core.maneuvers import BurnEvent, schedule
from spacesim.core.propulsion import Maneuver
from spacesim.core.simulation import Simulation
from spacesim.core.units import DAY
from spacesim.core.world import World

MAX_PREDICTION_STEPS = 20_000
PREDICTION_SAMPLES = 2_000  # target steps per horizon; eta still shortens steps in flybys
HORIZON_PERIODS = 1.5
OPEN_HORIZON = 30 * DAY


class MarkerKind(StrEnum):
    NODE = "node"
    PERIAPSIS = "periapsis"
    APOAPSIS = "apoapsis"
    ENCOUNTER = "encounter"
    IMPACT = "impact"


@dataclass(frozen=True, eq=False)  # an ndarray field makes == ambiguous: compare by identity
class Marker:
    kind: MarkerKind
    time: float
    offset: np.ndarray  # m, from the reference body
    body_name: str = ""
    segment: int = 0  # for apsides: the segment (burns fired before it) the marker belongs to


@dataclass(frozen=True)
class BurnRecord:
    """The orbit just after a burn. Apsides are radii (m) from the primary's centre."""

    time: float
    applied: float  # m/s
    cut_short: bool
    primary_name: str
    primary_radius: float
    periapsis: float | None
    apoapsis: float | None  # None when the orbit is open


@dataclass
class PredictedPath:
    """Samples of the craft's offset from the reference body; grows across advance() calls.

    segment[k] counts the burns fired before sample k. A burn's sample appears twice, closing
    one segment and opening the next, so each segment can be drawn as one unbroken line.
    """

    craft_id: int
    reference_id: int | None
    times: list[float] = field(default_factory=list)
    offsets: list[np.ndarray] = field(default_factory=list)
    segment: list[int] = field(default_factory=list)
    markers: list[Marker] = field(default_factory=list)
    burns: list[BurnRecord] = field(default_factory=list)
    done: bool = False


class _Stop(Exception):
    """Raised from on_step to end a run_until call early."""


def _row(world: World, body_id: int | None) -> int | None:
    if body_id is None:
        return None
    try:
        return world.index_of(body_id)
    except KeyError:
        return None


def _period_term(world: World, craft_id: int) -> float:
    """HORIZON_PERIODS osculating periods of the craft, or OPEN_HORIZON if its orbit is open."""
    found = osculating_elements(world, craft_id)
    if found is None:
        return OPEN_HORIZON
    el = found[1]
    if el.is_open:
        return OPEN_HORIZON
    period = el.period(orbit_reference(world, craft_id)[2])
    return HORIZON_PERIODS * period if math.isfinite(period) and period > 0 else OPEN_HORIZON


class Predictor:
    """Predicts one craft's path, including its scheduled nodes and any `extra` ones."""

    def __init__(self, sim: Simulation, craft_id: int, extra: Sequence[Maneuver] = ()) -> None:
        live = sim.world
        if _row(live, craft_id) is None:
            raise ValueError(f"no body with id {craft_id}")
        # Test particles and belts do not pull on the craft: dropping them keeps each step cheap.
        drop = [b.id for b in live.bodies if not b.is_massive and b.id != craft_id]
        world = live.copy(drop=drop, drop_belts=True)
        craft = world.get(craft_id)
        for m in extra:
            schedule(craft, m)

        now = world.time
        self.craft_id = craft_id
        start = max(craft.maneuvers[-1].time, now) if craft.maneuvers else now
        self._horizon = start + _period_term(world, craft_id)
        self._base_max_dt = sim.max_dt
        self.sim = Simulation(
            world, self._max_dt(now), sim.max_substeps, sim.softening, sim.eta,
            pause_before_burn=False, perturbations=sim.perturbations,
        )
        self.path = PredictedPath(craft_id, find_primary(world, craft_id))
        self._steps = 0
        self._seg_apsides: list[tuple[float | None, float | None]] = []
        self._radii: list[float] = []  # |offset| of each sample, for apsis detection
        self._seen_events = 0
        self._soi_table: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        if self.path.reference_id is None:
            self.path.done = True  # nothing to measure the path against
            return
        self._append(now, self._offset(world), 0)
        self._seg_apsides = [self._apsides(world)]  # per segment: (periapsis, apoapsis) radii
        self._inside = self._containing_soi(world)

    def advance(self, wall_budget: float) -> bool:
        """Predict for about wall_budget seconds (plus at most one step); return done."""
        started = time.perf_counter()
        w = self.sim.world
        while not self.path.done:
            self.sim.run_until(w.time, 0)  # fire nodes due now, with the state at their time
            self._consume_events()
            if self.path.done:
                break
            if self._steps >= MAX_PREDICTION_STEPS or w.time >= self._horizon:
                self.path.done = True
                break
            left = wall_budget - (time.perf_counter() - started)
            if left <= 0:
                break
            try:
                self.sim.run_until(
                    self._horizon, MAX_PREDICTION_STEPS - self._steps, left, self._on_step
                )
            except _Stop:
                break
            self._consume_events()
        return self.path.done

    def _max_dt(self, now: float) -> float:
        """The live max_dt, raised so the rest of the horizon takes about PREDICTION_SAMPLES steps.

        Keeping the live value as a floor makes the prediction step exactly like the live sim
        whenever its steps are already that long.
        """
        return max(self._base_max_dt, (self._horizon - now) / PREDICTION_SAMPLES)

    # -- per step --------------------------------------------------------------------------

    def _on_step(self) -> None:
        w = self.sim.world
        self._steps += 1
        self._consume_events()
        if self.path.done:
            raise _Stop
        p = self.path
        if p.times[-1] != w.time:  # a burn at this time already added the sample
            self._append(w.time, self._offset(w), p.segment[-1])
        self._check_encounter(w)
        if self._steps >= MAX_PREDICTION_STEPS or w.time >= self._horizon:
            p.done = True
            raise _Stop

    def _offset(self, w: World) -> np.ndarray:
        return w.pos[w.index_of(self.craft_id)] - w.pos[w.index_of(self.path.reference_id)]

    def _append(self, t: float, offset: np.ndarray, seg: int) -> None:
        p = self.path
        p.times.append(t)
        p.offsets.append(offset)
        p.segment.append(seg)
        self._radii.append(math.hypot(*offset))
        if len(p.segment) >= 3 and p.segment[-3] == p.segment[-2] == seg:
            r0, r1, r2 = self._radii[-3:]
            if r1 < r0 and r1 <= r2:
                kind = MarkerKind.PERIAPSIS
            elif r1 > r0 and r1 >= r2:
                kind = MarkerKind.APOAPSIS
            else:
                kind = None
            if kind is not None:
                p.markers.append(Marker(kind, p.times[-2], p.offsets[-2], segment=seg))

    def _apsides(self, w: World) -> tuple[float | None, float | None]:
        """(periapsis, apoapsis) radii of the craft's osculating orbit about the reference."""
        found = osculating_elements(w, self.craft_id, circumbinary=False) if _row(w, self.craft_id) is not None else None
        if found is None or found[0] != self.path.reference_id:
            return None, None
        el = found[1]
        return el.periapsis, (None if el.is_open else el.apoapsis)

    def _label_boundary(self, closing: int) -> None:
        """Label the burn samples (indices closing, closing + 1) that are a segment's own apsis.

        The closing sample ends the old segment, the opening one starts the new segment; each is
        compared with the apsides of its segment's orbit. The path start is never labelled.
        """
        p = self.path
        if closing <= 0:
            return
        for index in (closing, closing + 1):
            seg = p.segment[index]
            r = self._radii[index]
            pe, ap = self._seg_apsides[seg] if seg < len(self._seg_apsides) else (None, None)
            for kind, target in ((MarkerKind.PERIAPSIS, pe), (MarkerKind.APOAPSIS, ap)):
                if target is None or abs(r - target) > 1e-3 * r:
                    continue
                if any(
                    m.kind is kind and m.segment == seg and m.time == p.times[index]
                    for m in p.markers
                ):
                    continue
                p.markers.append(Marker(kind, p.times[index], p.offsets[index], segment=seg))

    def _consume_events(self) -> None:
        events = self.sim.events
        while self._seen_events < len(events):
            ev = events[self._seen_events]
            self._seen_events += 1
            if isinstance(ev, CollisionEvent):
                self._soi_table = None  # massive bodies may have merged
                if ev.absorbed_id == self.craft_id:
                    offset = self.path.offsets[-1]  # the last sample before the impact
                    self.path.markers.append(
                        Marker(MarkerKind.IMPACT, ev.time, offset, ev.absorber_name)
                    )
                    self.path.done = True
                elif ev.absorbed_id == self.path.reference_id:
                    self.path.done = True
            elif isinstance(ev, BurnEvent) and ev.body_id == self.craft_id and not self.path.done:
                self._record_burn(ev)

    def _record_burn(self, ev: BurnEvent) -> None:
        w = self.sim.world
        p = self.path
        craft_row = _row(w, self.craft_id)
        present = craft_row is not None and _row(w, p.reference_id) is not None
        # A burn seen after a later step fired at (within ulps of) the last sample's time.
        offset = self._offset(w) if present and ev.time == w.time else p.offsets[-1]
        seg = p.segment[-1]
        if p.times[-1] != ev.time:
            self._append(ev.time, offset, seg)
        self._append(ev.time, offset, seg + 1)
        p.markers.append(Marker(MarkerKind.NODE, ev.time, offset))
        self._seg_apsides.append(self._apsides(w))  # the orbit the new segment follows
        self._label_boundary(len(p.times) - 2)

        primary_name, primary_radius, pe, ap = "", 0.0, None, None
        found = osculating_elements(w, self.craft_id, circumbinary=False) if craft_row is not None else None
        if found is not None:
            primary_id, el = found
            primary = w.get(primary_id)
            primary_name, primary_radius = primary.name, primary.radius
            pe, ap = el.periapsis, (None if el.is_open else el.apoapsis)
        p.burns.append(
            BurnRecord(ev.time, ev.applied, ev.cut_short, primary_name, primary_radius, pe, ap)
        )
        if craft_row is not None and not w.bodies[craft_row].maneuvers:
            self._horizon = ev.time + _period_term(w, self.craft_id)  # the last burn fired
            self.sim.max_dt = self._max_dt(ev.time)

    # -- encounters ------------------------------------------------------------------------

    def _build_soi_table(self, w: World) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Rows of massive bodies with a finite SOI, their parents' rows, and (m / M)^(2/5)."""
        rows, parents, factors = [], [], []
        for row, b in enumerate(w.bodies):
            if not b.is_massive or b.id == self.craft_id or b.parent_id is None:
                continue
            parent = w.get(b.parent_id)
            if parent.mass <= 0 or b.mass >= parent.mass:
                continue
            rows.append(row)
            parents.append(w.index_of(parent.id))
            factors.append((b.mass / parent.mass) ** 0.4)
        return np.array(rows, dtype=int), np.array(parents, dtype=int), np.array(factors)

    def _containing_soi(self, w: World) -> int | None:
        """Id of the massive body with the smallest finite SOI containing the craft, or None."""
        if self._soi_table is None:
            self._soi_table = self._build_soi_table(w)
        rows, parents, factors = self._soi_table
        if len(rows) == 0:
            return None
        pos = w.pos
        soi = np.linalg.norm(pos[rows] - pos[parents], axis=1) * factors
        dist = np.linalg.norm(pos[rows] - pos[w.index_of(self.craft_id)], axis=1)
        inside = dist < soi
        if not inside.any():
            return None
        return w.bodies[rows[np.argmin(np.where(inside, soi, np.inf))]].id

    def _check_encounter(self, w: World) -> None:
        inside = self._containing_soi(w)
        if inside != self._inside and inside is not None and inside != self.path.reference_id:
            self.path.markers.append(
                Marker(MarkerKind.ENCOUNTER, w.time, self.path.offsets[-1], w.get(inside).name)
            )
        self._inside = inside
