"""Import satellites from TLE text: CelesTrak URLs, fetching, and adding bodies (no imgui)."""

from __future__ import annotations

import threading
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import timedelta

from spacesim.app.add_body import KIND_DEFAULTS
from spacesim.app.state import AppState
from spacesim.core.bodies import Body, BodyKind
from spacesim.core.tle import (
    TleError,
    TleRecord,
    equatorial_to_ecliptic,
    tle_drag,
    tle_epoch,
    tle_state,
)
from spacesim.core.world import World

CELESTRAK_GROUPS = {
    "Space stations": "stations",
    "GPS": "gps-ops",
    "Geostationary": "geo",
    "Weather": "weather",
}
MAX_IMPORT = 1000
_BASE_URL = "https://celestrak.org/NORAD/elements/gp.php"


class FetchError(Exception):
    """A CelesTrak download failed; the message is fit to show the user."""


def celestrak_url(norad_id: int | None = None, group: str | None = None) -> str:
    if (norad_id is None) == (group is None):
        raise ValueError("give exactly one of norad_id and group")
    if norad_id is not None:
        return f"{_BASE_URL}?CATNR={int(norad_id)}&FORMAT=tle"
    return f"{_BASE_URL}?GROUP={urllib.parse.quote(str(group))}&FORMAT=tle"


def fetch_text(url: str, timeout: float = 10.0, opener=urllib.request.urlopen) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "SpaceSim"})
    try:
        with opener(request, timeout=timeout) as response:
            body = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as err:
        raise FetchError(f"Could not reach CelesTrak: HTTP {err.code} {err.reason}") from err
    except urllib.error.URLError as err:
        raise FetchError(f"Could not reach CelesTrak: {err.reason}") from err
    except (OSError, ValueError) as err:  # timeouts, resets, bad URLs
        raise FetchError(f"Could not reach CelesTrak: {err}") from err
    if "No GP data found" in body:
        raise FetchError("CelesTrak has no satellites for that query")
    return body


def default_parent(world: World) -> int | None:
    """Earth by name, else the first planet, else None."""
    earth = next((b for b in world.bodies if b.name == "Earth"), None)
    if earth is not None:
        return earth.id
    planet = next((b for b in world.bodies if b.kind is BodyKind.PLANET), None)
    return planet.id if planet is not None else None


@dataclass
class ImportReport:
    added: list[int] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    skipped: int = 0
    epoch_set: bool = False


PLAIN_GRAVITY_NOTE = (
    "Imported satellites follow plain gravity here (Drag and J2 is off or this body has "
    "neither), so they drift from their real positions over days."
)


def physics_note(perturbations: bool, parent: Body | None) -> str:
    """What the import dialog says about J2 and drag for satellites around `parent`."""
    felt = []
    if perturbations and parent is not None:
        if parent.j2 > 0:
            felt.append("this planet's J2")
        if parent.atmosphere:
            felt.append("a simple atmosphere")
    if not felt:
        return PLAIN_GRAVITY_NOTE
    return (
        f"Imported satellites feel {' and '.join(felt)}, so they stay near their real "
        "tracks for days but slowly drift."
    )


def import_records(state: AppState, records: list[TleRecord], parent_id: int) -> ImportReport:
    """Add each record as a satellite orbiting `parent_id`. Marks dirty once; no snapshot."""
    report = ImportReport()
    if not records:
        return report
    scenario = state.scenario
    world = scenario.simulation.world
    parent_row = world.index_of(parent_id)
    epoch = scenario.epoch
    try:
        if epoch is None:
            epoch = tle_epoch(records[0]) - timedelta(seconds=world.time)
        when = epoch + timedelta(seconds=world.time)
    except (OverflowError, ValueError) as err:  # TleError is a ValueError
        report.errors.append(
            "The simulation time is outside the range of calendar dates"
            if isinstance(err, OverflowError) or "range" in str(err)
            else str(err)
        )
        return report
    ecliptic = scenario.frame == "ecliptic"
    defaults = KIND_DEFAULTS[BodyKind.SATELLITE]
    report.skipped = max(0, len(records) - MAX_IMPORT)
    parent_pos = world.pos[parent_row].copy()
    parent_vel = world.vel[parent_row].copy()
    taken = {b.name for b in world.bodies}
    counters: dict[str, int] = {}
    bodies: list[Body] = []
    pos: list = []
    vel: list = []
    for rec in records[:MAX_IMPORT]:
        try:
            r, v = tle_state(rec, when)
        except TleError as err:
            report.errors.append(str(err))
            continue
        if ecliptic:
            r, v = equatorial_to_ecliptic(r), equatorial_to_ecliptic(v)
        name = unique_name_in(taken, rec.name, counters)
        taken.add(name)
        bodies.append(
            Body(name, BodyKind.SATELLITE, defaults.mass, defaults.radius,
                 parent_id=parent_id, color=defaults.color, drag=tle_drag(rec))
        )  # fmt: skip
        pos.append(parent_pos + r)
        vel.append(parent_vel + v)
    if not bodies:
        return report
    if scenario.epoch is None:
        scenario.epoch = epoch
        report.epoch_set = True
    report.added = world.add_many(bodies, pos, vel)
    state.mark_dirty()
    return report


def unique_name_in(taken: set[str], base: str, counters: dict[str, int] | None = None) -> str:
    """Like session.unique_name, against a set of names already taken.

    `counters` remembers the last suffix tried per base, so many equal names stay linear.
    """
    if base not in taken:
        return base
    counters = counters if counters is not None else {}
    n = counters.get(base, 1) + 1
    while f"{base} {n}" in taken:
        n += 1
    counters[base] = n
    return f"{base} {n}"


NORAD_MAX_DIGITS = 9
PARSE_DEBOUNCE = 0.3  # s of real time a pasted text must stay unchanged before it is parsed


def parse_norad_id(text: str) -> int | None:
    """The NORAD ID in `text`, or None unless it is 1 to 9 ASCII digits."""
    text = text.strip()
    if 0 < len(text) <= NORAD_MAX_DIGITS and text.isascii() and text.isdigit():
        return int(text)
    return None


def fetch_outcome(result: tuple[int, str, str] | None, current: int) -> tuple[str, str] | None:
    """(kind, payload) of a finished fetch, or None when absent or from an earlier dialog open."""
    if result is None or result[0] != current:
        return None
    return result[1], result[2]


class ParseState:
    """Debounce and staleness bookkeeping for off-thread parsing. Pure: `now` is passed in."""

    def __init__(self) -> None:
        self.generation = 0
        self.target: str | None = None  # the text whose parse is wanted
        self.started: str | None = None  # the text a worker was last started for
        self.changed_at = 0.0
        self.done: tuple[str, list[TleRecord], list[str]] | None = None

    def update(self, text: str, now: float, immediate: bool = False) -> int | None:
        """Note the current text. Returns a generation when a parse should start now."""
        if text != self.target:
            self.target = text
            self.generation += 1
            self.changed_at = now
        if text != self.started and (immediate or now - self.changed_at >= PARSE_DEBOUNCE):
            self.started = text
            return self.generation
        return None

    def accept(self, generation: int, text: str, records: list[TleRecord], errors: list[str]) -> bool:
        """Store a worker's result unless the text changed since it started."""
        if generation != self.generation or text != self.target:
            return False
        self.done = (text, records, errors)
        return True

    @property
    def busy(self) -> bool:
        return self.done is None or self.done[0] != self.target

    def result(self) -> tuple[list[TleRecord], list[str]]:
        """Records and errors for the target text (empty while still checking)."""
        if self.done is None or self.done[0] != self.target:
            return [], []
        return self.done[1], self.done[2]


class ResultSlot:
    """Where parse workers leave results for the draw thread; the newest one wins.

    Order is (opened, generation): the dialog open first, then the parse generation within it.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._item: tuple | None = None  # (owner, (opened, generation), *payload)

    def post(self, owner: object, generation: int, *payload, opened: int = 0) -> bool:
        """Store a result unless a newer one is already waiting."""
        order = (opened, generation)
        with self._lock:
            held = self._item
            if held is not None and held[1] > order:
                return False
            self._item = (owner, order, *payload)
            return True

    def take(self, owner: object) -> tuple | None:
        """The waiting result for `owner` as (generation, *payload), removing it."""
        with self._lock:
            held = self._item
            if held is None or held[0] is not owner:
                return None
            self._item = None
            return (held[1][1], *held[2:])
