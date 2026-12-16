"""Import satellites from TLE text: CelesTrak URLs, fetching, and adding bodies (no imgui)."""

from __future__ import annotations

import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import timedelta

from spacesim.app.add_body import KIND_DEFAULTS
from spacesim.app.state import AppState
from spacesim.core.bodies import Body, BodyKind
from spacesim.core.tle import TleError, TleRecord, equatorial_to_ecliptic, tle_epoch, tle_state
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


def import_records(state: AppState, records: list[TleRecord], parent_id: int) -> ImportReport:
    """Add each record as a satellite orbiting `parent_id`. Marks dirty once; no snapshot."""
    report = ImportReport()
    if not records:
        return report
    scenario = state.scenario
    world = scenario.simulation.world
    parent_row = world.index_of(parent_id)
    if scenario.epoch is None:
        scenario.epoch = tle_epoch(records[0]) - timedelta(seconds=world.time)
        report.epoch_set = True
    try:
        when = scenario.epoch + timedelta(seconds=world.time)
    except OverflowError:
        report.errors.append("The simulation time is outside the range of dates")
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
                 parent_id=parent_id, color=defaults.color)
        )  # fmt: skip
        pos.append(parent_pos + r)
        vel.append(parent_vel + v)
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
