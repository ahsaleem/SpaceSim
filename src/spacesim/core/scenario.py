"""Load and save scenarios as TOML. See README for the file format."""

import tomllib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import tomli_w

from spacesim.core.bodies import Body, BodyKind
from spacesim.core.kepler import OrbitalElements, elements_to_state, mean_to_true
from spacesim.core.simulation import Simulation
from spacesim.core.units import G, parse_quantity
from spacesim.core.world import World

_TOP_KEYS = {"name", "description", "time", "max_dt", "max_substeps", "barycentric", "body",
             "epoch", "frame", "start_paused"}
_BODY_KEYS = {
    "name", "kind", "mass", "radius", "parent", "color", "texture", "rotation_period",
    "orbit", "state", "emits_light",
}
_ORBIT_KEYS = {"a", "e", "i", "raan", "argp", "nu", "M"}


class ScenarioError(ValueError):
    pass


@dataclass
class Scenario:
    name: str
    description: str
    simulation: Simulation
    epoch: datetime | None = None
    frame: Literal["equatorial", "ecliptic"] = "equatorial"
    start_paused: bool = False


def _check_keys(raw: dict, allowed: set[str], where: str) -> None:
    for key in raw:
        if key not in allowed:
            raise ScenarioError(f"{where}unknown key '{key}'")


def _required(raw: dict, key: str) -> Any:
    if key not in raw:
        raise ValueError(f"missing '{key}'")
    return raw[key]


def _vector(value: Any, what: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"{what} must be a list of 3 numbers")
    return arr


def _parse_epoch(value: Any) -> datetime:
    if not isinstance(value, str):
        raise ScenarioError("'epoch' must be an ISO-8601 string")
    try:
        epoch = datetime.fromisoformat(value)
    except ValueError:
        raise ScenarioError(f"'epoch' is not an ISO-8601 time: '{value}'") from None
    if epoch.tzinfo is None:
        raise ScenarioError("'epoch' needs a timezone (e.g. a trailing Z)")
    return epoch.astimezone(UTC)


def _make_body(raw: dict) -> Body:
    kind_name = _required(raw, "kind")
    try:
        kind = BodyKind(kind_name)
    except ValueError:
        raise ValueError(f"unknown kind '{kind_name}'") from None
    mass = parse_quantity(_required(raw, "mass"), "kg")
    if "radius" in raw:
        radius = parse_quantity(raw["radius"], "m")
    elif kind is BodyKind.BLACK_HOLE:
        radius = 0.0
    else:
        raise ValueError("missing 'radius'")
    if "orbit" in raw and "state" in raw:
        raise ValueError("give either 'orbit' or 'state', not both")
    emits_light = raw.get("emits_light", False)
    if not isinstance(emits_light, bool):
        raise ScenarioError("'emits_light' must be true or false")
    return Body(
        name=raw["name"],
        kind=kind,
        mass=mass,
        radius=radius,
        color=tuple(float(c) for c in raw.get("color", (1.0, 1.0, 1.0))),
        texture=raw.get("texture"),
        rotation_period=parse_quantity(raw.get("rotation_period", 0.0), "s"),
        emits_light=emits_light,
    )


def _orbit_state(orbit: dict, mu: float) -> tuple[np.ndarray, np.ndarray]:
    _check_keys(orbit, _ORBIT_KEYS, "orbit: ")
    if "nu" in orbit and "M" in orbit:
        raise ValueError("orbit: give either 'nu' or 'M', not both")
    e = float(orbit.get("e", 0.0))
    if "M" in orbit:
        nu = mean_to_true(parse_quantity(orbit["M"], "deg"), e)
    else:
        nu = parse_quantity(orbit.get("nu", 0.0), "deg")
    el = OrbitalElements.from_a(
        parse_quantity(_required(orbit, "a"), "m"),
        e,
        i=parse_quantity(orbit.get("i", 0.0), "deg"),
        raan=parse_quantity(orbit.get("raan", 0.0), "deg"),
        argp=parse_quantity(orbit.get("argp", 0.0), "deg"),
        nu=nu,
    )
    return elements_to_state(mu, el)


def _resolution_order(raws: dict[str, dict]) -> list[str]:
    """Parents before children. Raises on unknown parents and cycles."""
    order: list[str] = []
    done: set[str] = set()
    for start in raws:
        chain: list[str] = []
        name: str | None = start
        while name is not None and name not in done:
            if name in chain:
                raise ScenarioError(f"body '{start}': parent cycle {' -> '.join([*chain, name])}")
            chain.append(name)
            parent = raws[name].get("parent")
            if parent is not None and parent not in raws:
                raise ScenarioError(f"body '{name}': unknown parent '{parent}'")
            name = parent
        for n in reversed(chain):
            order.append(n)
            done.add(n)
    return order


def _shift_to_barycentre(world: World) -> None:
    massive = world.massive
    if not massive.any():
        return
    m = np.array([b.mass for b in world.bodies])[massive]
    world.pos -= (m[:, None] * world.pos[massive]).sum(axis=0) / m.sum()
    world.vel -= (m[:, None] * world.vel[massive]).sum(axis=0) / m.sum()


def loads_scenario(text: str) -> Scenario:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ScenarioError(f"invalid TOML: {exc}") from None
    _check_keys(data, _TOP_KEYS, "")
    if "name" not in data:
        raise ScenarioError("missing 'name'")
    if not isinstance(data["name"], str):
        raise ScenarioError("'name' must be a string")
    epoch = _parse_epoch(data["epoch"]) if "epoch" in data else None
    frame = data.get("frame", "equatorial")
    if frame not in ("equatorial", "ecliptic"):
        raise ScenarioError("'frame' must be \"equatorial\" or \"ecliptic\"")
    start_paused = data.get("start_paused", False)
    if not isinstance(start_paused, bool):
        raise ScenarioError("'start_paused' must be true or false")
    entries = data.get("body", [])
    if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
        raise ScenarioError("'body' must be a list of [[body]] tables")

    raws: dict[str, dict] = {}
    for raw in entries:
        if "name" not in raw:
            raise ScenarioError("a [[body]] is missing 'name'")
        if not isinstance(raw["name"], str):
            raise ScenarioError("a [[body]] 'name' must be a string")
        if raw["name"] in raws:
            raise ScenarioError(f"body '{raw['name']}': duplicate name")
        _check_keys(raw, _BODY_KEYS, f"body '{raw['name']}': ")
        raws[raw["name"]] = raw

    world = World()
    ids: dict[str, int] = {}
    for name in _resolution_order(raws):
        raw = raws[name]
        try:
            body = _make_body(raw)
            parent_name = raw.get("parent")
            if parent_name is None:
                if "orbit" in raw:
                    raise ValueError("'orbit' needs a 'parent'")
                base_pos, base_vel, parent_mass = np.zeros(3), np.zeros(3), 0.0
            else:
                body.parent_id = ids[parent_name]
                row = world.index_of(body.parent_id)
                base_pos, base_vel = world.pos[row], world.vel[row]
                parent_mass = world.bodies[row].mass
            if "orbit" in raw:
                r, v = _orbit_state(raw["orbit"], G * (parent_mass + body.mass))
            elif "state" in raw:
                r = _vector(_required(raw["state"], "pos"), "state.pos")
                v = _vector(_required(raw["state"], "vel"), "state.vel")
            elif parent_name is None:
                r, v = np.zeros(3), np.zeros(3)
            else:
                raise ValueError("a body with a parent needs 'orbit' or 'state'")
        except ScenarioError as exc:
            raise ScenarioError(f"body '{name}': {exc}") from None
        except (ValueError, TypeError) as exc:
            raise ScenarioError(f"body '{name}': {exc}") from None
        ids[name] = world.add(body, base_pos + r, base_vel + v)

    try:
        if data.get("barycentric", True):
            _shift_to_barycentre(world)
        world.time = float(data.get("time", 0.0))
        sim = Simulation(
            world,
            max_dt=parse_quantity(data.get("max_dt", 10.0), "s"),
            max_substeps=int(data.get("max_substeps", 500)),
        )
    except (ValueError, TypeError) as exc:
        raise ScenarioError(str(exc)) from None
    sim.paused = start_paused
    return Scenario(data["name"], data.get("description", ""), sim, epoch, frame, start_paused)


def load_scenario(path: str | Path) -> Scenario:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise ScenarioError("not a UTF-8 text file") from None
    return loads_scenario(text)


def dumps_scenario(scenario: Scenario) -> str:
    sim = scenario.simulation
    world = sim.world
    bodies = []
    for row, b in enumerate(world.bodies):
        pos, vel = world.pos[row].copy(), world.vel[row].copy()
        entry: dict[str, Any] = {"name": b.name, "kind": str(b.kind), "mass": b.mass,
                                 "radius": b.radius}
        if b.parent_id is not None:
            parent_row = world.index_of(b.parent_id)
            entry["parent"] = world.bodies[parent_row].name
            pos -= world.pos[parent_row]
            vel -= world.vel[parent_row]
        entry["color"] = list(b.color)
        if b.texture:
            entry["texture"] = b.texture
        if b.rotation_period:
            entry["rotation_period"] = b.rotation_period
        if b.emits_light:
            entry["emits_light"] = True
        entry["state"] = {"pos": pos.tolist(), "vel": vel.tolist()}
        bodies.append(entry)
    doc: dict[str, Any] = {
        "name": scenario.name,
        "description": scenario.description,
    }
    if scenario.epoch is not None:
        doc["epoch"] = scenario.epoch.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    if scenario.frame == "ecliptic":
        doc["frame"] = "ecliptic"
    if scenario.start_paused:
        doc["start_paused"] = True
    doc |= {
        "time": world.time,
        "max_dt": sim.max_dt,
        "max_substeps": sim.max_substeps,
        "barycentric": False,
        "body": bodies,
    }
    return tomli_w.dumps(doc)


def save_scenario(scenario: Scenario, path: str | Path) -> None:
    Path(path).write_text(dumps_scenario(scenario), encoding="utf-8")
