"""Load and save scenarios as TOML. See README for the file format."""

import math
import tomllib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import tomli_w

from spacesim.core.belts import MAX_TOTAL_ROCKS, Belt
from spacesim.core.bodies import Body, BodyKind, Rings
from spacesim.core.events import Notice
from spacesim.core.kepler import OrbitalElements, elements_to_state, mean_to_true
from spacesim.core.maneuvers import schedule
from spacesim.core.propulsion import Engine, Maneuver
from spacesim.core.simulation import Simulation
from spacesim.core.tle import equatorial_to_ecliptic
from spacesim.core.units import G, parse_quantity
from spacesim.core.world import World

_TOP_KEYS = {"name", "description", "time", "max_dt", "max_substeps", "barycentric", "body",
             "epoch", "frame", "start_paused", "pause_before_burn", "perturbations", "belt"}
_BODY_KEYS = {
    "name", "kind", "mass", "radius", "parent", "color", "texture", "rotation_period",
    "orbit", "state", "emits_light", "engine", "maneuver", "j2", "pole", "atmosphere", "drag",
    "rings", "comet",
}
_RINGS_KEYS = {"inner", "outer", "color", "opacity"}
_BELT_KEYS = {"name", "parent", "inner", "outer", "count", "max_e", "tilt", "spread", "color", "seed"}
_ENGINE_KEYS = {"isp", "propellant"}
_MANEUVER_KEYS = {"time", "prograde", "normal", "radial"}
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


def _frame_pole(frame: str) -> tuple[float, float, float]:
    """Default spin axis: the frame's z axis, i.e. Earth's celestial pole when ecliptic."""
    z = np.array([0.0, 0.0, 1.0])
    if frame == "ecliptic":
        z = equatorial_to_ecliptic(z)
    return (float(z[0]), float(z[1]), float(z[2]))


def _number(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ScenarioError(f"'{what}' must be a plain number")
    return float(value)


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


def _maneuver_time(value: Any, epoch: datetime | None) -> float:
    if isinstance(value, datetime) or (
        isinstance(value, str) and value[:4].isdigit() and "-" in value[:8]
    ):
        if epoch is None:
            raise ValueError("a manoeuvre time given as a date needs 'epoch' to be set")
        if isinstance(value, str):
            try:
                value = datetime.fromisoformat(value)
            except ValueError:
                raise ValueError(f"manoeuvre time is not an ISO-8601 time: '{value}'") from None
        if value.tzinfo is None:
            raise ValueError("a manoeuvre time given as a date needs a timezone")
        return (value.astimezone(UTC) - epoch).total_seconds()
    return parse_quantity(value, "s")


def _make_engine(raw: Any) -> Engine:
    if not isinstance(raw, dict):
        raise TypeError("'engine' must be a table with 'isp' and 'propellant'")
    _check_keys(raw, _ENGINE_KEYS, "engine: ")
    return Engine(
        parse_quantity(_required(raw, "isp"), "s"),
        parse_quantity(_required(raw, "propellant"), "kg"),
    )


def _make_maneuvers(raw: Any, epoch: datetime | None) -> list[Maneuver]:
    if not isinstance(raw, list) or not all(isinstance(n, dict) for n in raw):
        raise ValueError("'maneuver' must be a list of [[body.maneuver]] tables")
    out = []
    for node in raw:
        _check_keys(node, _MANEUVER_KEYS, "maneuver: ")
        out.append(Maneuver(
            _maneuver_time(_required(node, "time"), epoch),
            parse_quantity(node.get("prograde", 0.0), "m/s"),
            parse_quantity(node.get("normal", 0.0), "m/s"),
            parse_quantity(node.get("radial", 0.0), "m/s"),
        ))
    return out


def _make_rings(raw: Any) -> Rings:
    if not isinstance(raw, dict):
        raise TypeError("'rings' must be a table with 'inner' and 'outer'")
    _check_keys(raw, _RINGS_KEYS, "rings: ")
    return Rings(
        parse_quantity(_required(raw, "inner"), "m"),
        parse_quantity(_required(raw, "outer"), "m"),
        tuple(float(c) for c in raw.get("color", (0.85, 0.8, 0.7))),
        _number(raw.get("opacity", 0.8), "opacity"),
    )


def _make_belt(raw: Any, ids: dict[str, int]) -> Belt:
    if not isinstance(raw, dict):
        raise ScenarioError("'belt' must be a list of [[belt]] tables")
    name = raw.get("name")
    if not isinstance(name, str):
        raise ScenarioError("a [[belt]] needs a 'name' string")
    where = f"belt '{name}': "
    _check_keys(raw, _BELT_KEYS, where)
    try:
        parent = _required(raw, "parent")
        names = [parent] if isinstance(parent, str) else parent
        if not isinstance(names, list) or len(names) not in (1, 2) or not all(
            isinstance(n, str) for n in names
        ):
            raise ValueError("'parent' must be a body name or a list of two body names")
        for n in names:
            if n not in ids:
                raise ValueError(f"unknown parent '{n}'")
        count = _required(raw, "count")
        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError("'count' must be a whole number")
        seed = raw.get("seed", 0)
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("'seed' must be a whole number")
        belt_ids = tuple(ids[n] for n in names)
        return Belt(
            name=name,
            parent=belt_ids[0] if len(belt_ids) == 1 else belt_ids,
            inner=parse_quantity(_required(raw, "inner"), "m"),
            outer=parse_quantity(_required(raw, "outer"), "m"),
            count=count,
            max_e=_number(raw.get("max_e", 0.1), "max_e"),
            tilt=math.radians(_number(raw.get("tilt", 0.0), "tilt")),
            spread=math.radians(_number(raw.get("spread", math.degrees(0.05)), "spread")),
            color=tuple(float(c) for c in raw.get("color", (0.6, 0.55, 0.5))),
            seed=seed,
        )
    except ScenarioError as exc:
        raise ScenarioError(f"{where}{exc}") from None
    except (ValueError, TypeError) as exc:
        msg = str(exc)
        raise ScenarioError(msg if msg.startswith(where) else f"{where}{msg}") from None


def _make_body(raw: dict, frame: str, epoch: datetime | None = None) -> Body:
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
    atmosphere = raw.get("atmosphere", False)
    if not isinstance(atmosphere, bool):
        raise ScenarioError("'atmosphere' must be true or false")
    comet = raw.get("comet", False)
    if not isinstance(comet, bool):
        raise ScenarioError("'comet' must be true or false")
    pole = tuple(_vector(raw["pole"], "pole")) if "pole" in raw else _frame_pole(frame)
    engine = _make_engine(raw["engine"]) if "engine" in raw else None
    maneuvers = _make_maneuvers(raw["maneuver"], epoch) if "maneuver" in raw else []
    if maneuvers and engine is None:
        raise ValueError("manoeuvre nodes need an engine")
    body = Body(
        name=raw["name"],
        kind=kind,
        mass=mass,
        radius=radius,
        color=tuple(float(c) for c in raw.get("color", (1.0, 1.0, 1.0))),
        texture=raw.get("texture"),
        rotation_period=parse_quantity(raw.get("rotation_period", 0.0), "s"),
        emits_light=emits_light,
        engine=engine,
        j2=_number(raw.get("j2", 0.0), "j2"),
        pole=pole,
        atmosphere=atmosphere,
        drag=_number(raw.get("drag", 0.0), "drag"),
        rings=_make_rings(raw["rings"]) if "rings" in raw else None,
        comet=comet,
    )
    for m in maneuvers:
        schedule(body, m)
    return body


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
    pause_before_burn = data.get("pause_before_burn", False)
    if not isinstance(pause_before_burn, bool):
        raise ScenarioError("'pause_before_burn' must be true or false")
    perturbations = data.get("perturbations", True)
    if not isinstance(perturbations, bool):
        raise ScenarioError("'perturbations' must be true or false")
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
            body = _make_body(raw, frame, epoch)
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

    belt_entries = data.get("belt", [])
    if not isinstance(belt_entries, list):
        raise ScenarioError("'belt' must be a list of [[belt]] tables")
    belts = [_make_belt(raw, ids) for raw in belt_entries]
    total = sum(b.count for b in belts)
    if total > MAX_TOTAL_ROCKS:
        raise ScenarioError(f"belts total {total:,} rocks; the limit is {MAX_TOTAL_ROCKS:,}")
    for belt in belts:
        try:
            world.add_belt(belt)
        except ValueError as exc:
            msg = str(exc)
            where = f"belt '{belt.name}': "
            raise ScenarioError(msg if msg.startswith(where) else f"{where}{msg}") from None

    try:
        if data.get("barycentric", True):
            _shift_to_barycentre(world)
        world.time = float(data.get("time", 0.0))
        sim = Simulation(
            world,
            max_dt=parse_quantity(data.get("max_dt", 10.0), "s"),
            max_substeps=int(data.get("max_substeps", 500)),
            pause_before_burn=pause_before_burn,
            perturbations=perturbations,
        )
    except (ValueError, TypeError) as exc:
        raise ScenarioError(str(exc)) from None
    sim.paused = start_paused
    for body in world.bodies:
        past = sum(1 for m in body.maneuvers if m.time < world.time)
        if past:
            body.maneuvers = [m for m in body.maneuvers if m.time >= world.time]
            sim.events.append(Notice(
                world.time, f"{body.name}: dropped {past} manoeuvre node(s) already in the past"
            ))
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
    default_pole = _frame_pole(scenario.frame)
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
        if b.j2 > 0:
            entry["j2"] = b.j2
        if np.abs(np.array(b.pole) - np.array(default_pole)).max() > 1e-9:
            entry["pole"] = list(b.pole)
        if b.atmosphere:
            entry["atmosphere"] = True
        if b.drag > 0:
            entry["drag"] = b.drag
        if b.rings is not None:
            entry["rings"] = {"inner": b.rings.inner, "outer": b.rings.outer,
                              "color": list(b.rings.color), "opacity": b.rings.opacity}
        if b.comet:
            entry["comet"] = True
        if b.engine is not None:
            entry["engine"] = {"isp": float(b.engine.isp), "propellant": float(b.engine.propellant)}
        if b.maneuvers:
            entry["maneuver"] = [
                {"time": float(m.time), "prograde": float(m.prograde),
                 "normal": float(m.normal), "radial": float(m.radial)}
                for m in b.maneuvers
            ]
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
    if sim.pause_before_burn:
        doc["pause_before_burn"] = True
    if not sim.perturbations:
        doc["perturbations"] = False
    belt_docs = []
    for belt in world.belts:
        parents = [world.get(i).name for i in belt.parent_ids]
        belt_docs.append({
            "name": belt.name,
            "parent": parents[0] if len(parents) == 1 else parents,
            "inner": belt.inner, "outer": belt.outer, "count": belt.count,
            "max_e": belt.max_e, "tilt": math.degrees(belt.tilt),
            "spread": math.degrees(belt.spread), "color": list(belt.color), "seed": belt.seed,
        })
    doc |= {
        "time": world.time,
        "max_dt": sim.max_dt,
        "max_substeps": sim.max_substeps,
        "barycentric": False,
        "body": bodies,
    }
    if belt_docs:
        doc["belt"] = belt_docs
    return tomli_w.dumps(doc)


def save_scenario(scenario: Scenario, path: str | Path) -> None:
    Path(path).write_text(dumps_scenario(scenario), encoding="utf-8")
