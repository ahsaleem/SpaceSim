"""App commands: everything the panels and viewport do that is not drawing (no imgui, no GL)."""

from __future__ import annotations

import math
import random
from dataclasses import replace
from pathlib import Path

import numpy as np

from spacesim.app.orbit_draft import OrbitDraft
from spacesim.app.state import AppState
from spacesim.core.belts import MAX_TOTAL_ROCKS, Belt
from spacesim.core.bodies import MAX_DRAG, MAX_J2, TEST_PARTICLE_KINDS, Body, BodyKind, Rings
from spacesim.core.collisions import CollisionEvent
from spacesim.core.events import Event
from spacesim.core.hierarchy import circumbinary_pair
from spacesim.core.kepler import OrbitalElements, elements_to_state, state_to_elements
from spacesim.core.maneuvers import BurnEvent, NodeAt, apply_burn, node_time, schedule
from spacesim.core.propulsion import Engine, Maneuver
from spacesim.core.scenario import ScenarioError, load_scenario, save_scenario
from spacesim.core.simulation import drain_notices
from spacesim.core.units import G
from spacesim.core.world import World
from spacesim.render.camera import project_to_screen
from spacesim.render.geometry import ray_sphere_pick
from spacesim.render.renderer import Ghost
from spacesim.render.trails import Trails

WARP_STEPS = (0.1, 1, 10, 100, 1e3, 1e4, 1e5, 1e6, 1e7)

FOCUS_MIN_FACTOR = 1.05  # camera.min_distance = this * radius
FOCUS_DISTANCE_FACTOR = 4.0  # distance after a focus that had to move the camera
FOCUS_MAX_FACTOR = 1000.0  # a distance beyond this * radius is reset on focus
MIN_FOCUS_RADIUS = 1.0  # m; keeps the camera off a zero-radius body
LABEL_MIN_PX = 2.0  # bodies smaller than this on screen lose their label in a crowd
LABEL_CROWD = 50  # "a crowd": more bodies than this on screen

# What the renderer drew last frame: {body_id: (render-space centre, displayed radius)}.
DrawList = dict[int, tuple[np.ndarray, float]]


def _world(state: AppState) -> World:
    return state.scenario.simulation.world


def _ids(world: World) -> set[int]:
    return {b.id for b in world.bodies}


def warp_up(state: AppState) -> None:
    sim = state.scenario.simulation
    sim.time_warp = next((s for s in WARP_STEPS if s > sim.time_warp), WARP_STEPS[-1])


def warp_down(state: AppState) -> None:
    sim = state.scenario.simulation
    sim.time_warp = next((s for s in reversed(WARP_STEPS) if s < sim.time_warp), WARP_STEPS[0])


def set_warp_index(state: AppState, index: int) -> None:
    """Set the warp to WARP_STEPS[index], clamping an out-of-range index (typed slider entry)."""
    state.scenario.simulation.time_warp = WARP_STEPS[min(max(index, 0), len(WARP_STEPS) - 1)]


def toggle_pause(state: AppState) -> None:
    sim = state.scenario.simulation
    sim.paused = not sim.paused


def select(state: AppState, body_id: int | None) -> None:
    if state.edit is not None and state.edit.body_id != body_id:
        end_edit(state)
    state.selected_id = body_id
    state.selected_belt = None


def select_belt(state: AppState, belt_id: int | None) -> None:
    """Select a belt (or None); a belt and a body are never selected together."""
    end_edit(state)
    state.selected_id = None
    state.selected_belt = belt_id


def focus(state: AppState, body_id: int) -> None:
    radius = max(_world(state).get(body_id).radius, MIN_FOCUS_RADIUS)
    cam = state.camera
    cam.target_id = body_id
    cam.min_distance = FOCUS_MIN_FACTOR * radius
    if not cam.min_distance <= cam.distance <= FOCUS_MAX_FACTOR * radius:
        cam.distance = max(FOCUS_DISTANCE_FACTOR * radius, cam.min_distance)


def focus_default(state: AppState) -> None:
    """Focus the first star or planet, else the heaviest body; untarget an empty world."""
    bodies = _world(state).bodies
    if not bodies:
        state.camera.target_id = None
        return
    body = next((b for b in bodies if b.kind in (BodyKind.STAR, BodyKind.PLANET)), None)
    if body is None:
        body = max(bodies, key=lambda b: b.mass)
    focus(state, body.id)


def _require_massive(world: World, parent_id: int) -> None:
    parent = world.get(parent_id)
    if not parent.is_massive:
        raise ValueError(
            f"parent '{parent.name}' is too light to orbit; "
            "pick a star, planet, moon or black hole"
        )


def _edit_frame(world: World, body: Body) -> tuple[np.ndarray, np.ndarray, float, int | None] | None:
    """(centre_pos, centre_vel, mu, partner_id) of the frame a body's orbit is edited in, or None.

    Normally the parent. A body orbiting both bodies of a tight binary that includes its parent
    (orbit_reference's barycentric case) is edited about the pair's barycentre, with mu summed over
    the pair and the body; partner_id is then the parent's companion.
    """
    if body.parent_id is None or body.parent_id not in _ids(world):
        return None
    parent = world.get(body.parent_id)
    pair = circumbinary_pair(world, body.id)
    if pair is not None and body.parent_id in pair:
        partner = world.get(pair[1] if pair[0] == body.parent_id else pair[0])
        rows = [world.index_of(parent.id), world.index_of(partner.id)]
        masses = np.array([parent.mass, partner.mass])
        total = masses.sum()
        centre_pos = (world.pos[rows] * masses[:, None]).sum(axis=0) / total
        centre_vel = (world.vel[rows] * masses[:, None]).sum(axis=0) / total
        return centre_pos, centre_vel, G * (total + body.mass), partner.id
    j = world.index_of(parent.id)
    return world.pos[j].copy(), world.vel[j].copy(), G * (parent.mass + body.mass), None


def edit_frame_name(state: AppState, body_id: int) -> str:
    """What a body's orbit is edited around: its parent's name, or "A + B" for a binary pair."""
    world = _world(state)
    body = world.get(body_id)
    frame = _edit_frame(world, body)
    if frame is None:
        return "nothing"
    names = [world.get(body.parent_id).name]
    if frame[3] is not None:
        names.append(world.get(frame[3]).name)
    return " + ".join(names)


def parent_elements(state: AppState, body_id: int) -> OrbitalElements | None:
    """Elements of a body in the frame apply_elements uses (parent, or binary barycentre), or None."""
    world = _world(state)
    frame = _edit_frame(world, world.get(body_id))
    if frame is None:
        return None
    centre_pos, centre_vel, mu, _ = frame
    i = world.index_of(body_id)
    return state_to_elements(mu, world.pos[i] - centre_pos, world.vel[i] - centre_vel)


def add_body(state: AppState, body: Body, parent_id: int, el: OrbitalElements) -> int:
    """Add `body` on the orbit `el` around `parent_id` (relative to its current state); select it."""
    world = _world(state)
    _require_massive(world, parent_id)
    parent = world.get(parent_id)
    body.parent_id = parent_id
    mu = G * (parent.mass + body.mass)
    dr, dv = elements_to_state(mu, el)
    pi = world.index_of(parent_id)
    body_id = world.add(body, world.pos[pi] + dr, world.vel[pi] + dv)
    world.invalidate()
    state.selected_id = body_id
    state.selected_belt = None
    state.mark_dirty()
    state.status = f"Added {body.name}"
    return body_id


def add_body_free(state: AppState, body: Body, pos_rel, vel_rel) -> int:
    """Add `body` with no parent, offset from the camera target's current state (origin if none)."""
    world = _world(state)
    pos = np.asarray(pos_rel, dtype=np.float64)
    vel = np.asarray(vel_rel, dtype=np.float64)
    tid = state.camera.target_id
    if tid in _ids(world):
        row = world.index_of(tid)
        pos = world.pos[row] + pos
        vel = world.vel[row] + vel
    body.parent_id = None
    body_id = world.add(body, pos, vel)
    world.invalidate()
    state.selected_id = body_id
    state.selected_belt = None
    state.mark_dirty()
    state.status = f"Added {body.name}"
    return body_id


def apply_elements(state: AppState, body_id: int, el: OrbitalElements) -> None:
    """Re-place a body on `el` in its edit frame (see parent_elements); its moons move along."""
    world = _world(state)
    body = world.get(body_id)
    frame = _edit_frame(world, body)
    if frame is None:
        raise ValueError(f"{body.name} has no parent to orbit")
    _require_massive(world, body.parent_id)
    centre_pos, centre_vel, mu, _ = frame
    dr, dv = elements_to_state(mu, el)
    bi = world.index_of(body_id)
    world.shift_family(body_id, centre_pos + dr - world.pos[bi], centre_vel + dv - world.vel[bi])
    state.trails.forget(body_id)
    state.mark_dirty()
    state.status = f"Updated orbit of {body.name}"


def begin_edit(state: AppState, body_id: int) -> None:
    """Start editing a body's orbit in its edit frame; the draft is shown as a ghost orbit."""
    world = _world(state)
    body = world.get(body_id)
    frame = _edit_frame(world, body)
    if frame is None:
        state.status = f"{body.name} has no parent to orbit"
        return
    if not world.get(body.parent_id).is_massive:
        state.status = f"{world.get(body.parent_id).name} is too light to orbit"
        return
    el = parent_elements(state, body_id)
    if el.is_open:
        state.status = "Open orbit - edit by burns or scenario file"
        return
    state.edit = OrbitDraft.for_parent(world, body.parent_id, body.mass, el, body_id, frame[3])
    sync_ghost(state)


def end_edit(state: AppState) -> None:
    if state.edit is not None:
        state.edit = None
        state.ghost = None


def sync_ghost(state: AppState) -> None:
    """Show the edit draft as the ghost orbit (call after the draft changes)."""
    draft = state.edit
    state.ghost = None if draft is None else Ghost(draft.parent_id, draft.elements(), draft.partner_id)


def set_appearance(
    state: AppState,
    body_id: int,
    *,
    color: tuple[float, float, float] | None = None,
    texture: str | None = None,
    rotation_period: float | None = None,
    emits_light: bool | None = None,
) -> None:
    """Change how a body looks; arguments left at None stay as they are, texture "" clears it."""
    world = _world(state)
    body = world.get(body_id)
    if color is not None:
        body.color = (float(color[0]), float(color[1]), float(color[2]))
    if texture is not None:
        body.texture = texture or None
    if rotation_period is not None:
        body.rotation_period = max(0.0, float(rotation_period))
    if emits_light is not None:
        body.emits_light = bool(emits_light)
    world.invalidate()
    state.mark_dirty()


def set_physics(
    state: AppState,
    body_id: int,
    *,
    j2: float | None = None,
    atmosphere: bool | None = None,
    drag: float | None = None,
) -> None:
    """Change a body's J2, atmosphere flag or drag; None stays as is. A bad value raises ValueError, no change."""
    world = _world(state)
    body = world.get(body_id)
    if j2 is not None and not (math.isfinite(j2) and 0.0 <= j2 < MAX_J2):
        raise ValueError(f"j2 must be in [0, {MAX_J2}), got {j2}")
    if drag is not None and not (math.isfinite(drag) and 0.0 <= drag <= MAX_DRAG):
        raise ValueError(f"drag must be in [0, {MAX_DRAG:g}] m^2/kg, got {drag}")
    if j2 is not None:
        body.j2 = float(j2)
    if atmosphere is not None:
        body.atmosphere = bool(atmosphere)
    if drag is not None:
        body.drag = float(drag)
    world.invalidate()
    state.mark_dirty()


def open_scenario(state: AppState, path: Path) -> bool:
    """Replace the scenario with the file at `path`; on failure change nothing but the status."""
    try:
        scenario = load_scenario(path)
    except (ScenarioError, OSError) as err:
        state.status = f"Could not open {path.name}: {err}"
        return False
    scenario.simulation.time_warp = state.scenario.simulation.time_warp
    state.scenario = scenario
    # an old Trails would stop recording if world time went backwards
    state.trails = Trails(state.options.trail_length)
    state.selected_id = None
    state.selected_belt = None
    end_edit(state)  # body ids restart with the new world
    state.seen_events = 0
    state.scenario_path = path
    state.take_snapshot()
    focus_default(state)
    state.status = f"Opened {path.name}"
    return True


def save_scenario_as(state: AppState, path: Path) -> None:
    save_scenario(state.scenario, path)
    state.scenario_path = path
    state.take_snapshot()
    state.status = f"Saved {path.name}"


def event_text(event: Event) -> str:
    return event.text


def remove_body(state: AppState, body_id: int) -> None:
    world = _world(state)
    body = world.get(body_id)
    if state.camera.target_id == body_id and body.parent_id is not None:
        focus(state, body.parent_id)
    world.remove(body_id)
    drain_notices(state.scenario.simulation)  # belts that went with it
    state.trails.forget(body_id)
    state.mark_dirty()
    state.status = f"Removed {body.name}"
    sync_after_world_change(state)


def sync_after_world_change(state: AppState) -> None:
    """Drop references to vanished bodies and report new collision events. Call every frame."""
    sim = state.scenario.simulation
    world = sim.world
    live = _ids(world)
    new_events = sim.events[state.seen_events :]

    if state.selected_id is not None and state.selected_id not in live:
        state.selected_id = None
    if state.selected_belt is not None and all(b.id != state.selected_belt for b in world.belts):
        state.selected_belt = None
    if state.edit is not None and not state.edit.is_valid_in(world):
        end_edit(state)

    target = state.camera.target_id
    if target is not None and target not in live:
        for event in new_events:  # follow the target through (possibly chained) absorptions
            if isinstance(event, CollisionEvent) and event.absorbed_id == target:
                target = event.absorber_id
        if target in live:
            focus(state, target)
        else:
            focus_default(state)

    if new_events:
        state.status = event_text(new_events[-1])
    state.seen_events = len(sim.events)


def pick_body(state: AppState, drawn: DrawList, x: float, y: float, w: int, h: int) -> int | None:
    """Body under pixel (x, y) (top-left origin) of a w x h viewport, from the last draw."""
    if w < 1 or h < 1 or not drawn:
        return None
    live = _ids(state.scenario.simulation.world)  # last_draw may predate an absorption
    ids = [i for i in drawn if i in live]
    if not ids:
        return None
    centres = np.array([drawn[i][0] for i in ids], dtype=np.float64)
    radii = np.array([drawn[i][1] for i in ids], dtype=np.float64)
    origin, direction = state.camera.screen_ray(x, y, w, h)
    row = ray_sphere_pick(origin, direction, centres, radii)
    return None if row is None else ids[row]


def label_positions(
    state: AppState, drawn: DrawList, w: int, h: int
) -> list[tuple[str, float, float]]:
    """(name, x, y) pixel anchors for body labels, top-left origin.

    Bodies behind the camera or off screen get no label. When more than LABEL_CROWD bodies are
    on screen, bodies whose true size is under LABEL_MIN_PX pixels lose theirs too.
    """
    if w < 1 or h < 1 or not drawn:
        return []
    world = _world(state)
    cam = state.camera
    live = _ids(world)
    ids = [i for i in drawn if i in live]
    if not ids:
        return []
    centres = np.array([drawn[i][0] for i in ids], dtype=np.float64)
    px, visible = project_to_screen(centres, cam.view(), cam.projection(w / h), w, h)
    on_screen = visible & (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
    if not on_screen.any():
        return []
    keep = on_screen
    if on_screen.sum() > LABEL_CROWD:
        dist = np.linalg.norm(centres - cam.eye_offset(), axis=1)
        m_per_px = 2.0 * np.maximum(dist, 1e-300) * math.tan(cam.fov_y / 2.0) / h
        true_radius = np.array([world.get(i).radius for i in ids])
        keep = on_screen & (2.0 * true_radius / m_per_px >= LABEL_MIN_PX)
    return [
        (world.get(body_id).name, float(px[k, 0]), float(px[k, 1]))
        for k, body_id in enumerate(ids)
        if keep[k]
    ]


def _test_particle(state: AppState, body_id: int) -> Body:
    body = _world(state).get(body_id)
    if body.kind not in TEST_PARTICLE_KINDS:
        raise ValueError(f"{body.name}: only satellites and asteroids can carry an engine")
    return body


def set_engine(state: AppState, body_id: int, isp: float, propellant: float) -> None:
    """Give a test particle an engine, or change its Isp and propellant; changes nothing on error."""
    body = _test_particle(state, body_id)
    engine = Engine(float(isp), float(propellant))  # validates the numbers
    if engine.propellant >= body.mass:
        raise ValueError(f"engine: propellant must be less than the body's mass ({body.mass:.6g} kg)")
    body.engine = engine
    _world(state).invalidate()
    state.mark_dirty()


def remove_engine(state: AppState, body_id: int) -> None:
    body = _test_particle(state, body_id)
    body.engine = None
    body.maneuvers.clear()
    _world(state).invalidate()
    state.mark_dirty()


def burn_now(state: AppState, body_id: int, prograde: float, normal: float, radial: float) -> BurnEvent:
    _test_particle(state, body_id)
    world = _world(state)
    event = apply_burn(world, body_id, prograde, normal, radial)
    state.scenario.simulation.events.append(event)
    world.invalidate()
    state.mark_dirty()
    return event


def add_node(state: AppState, body_id: int, at: NodeAt, duration: float = 0.0) -> int:
    body = _test_particle(state, body_id)
    if body.engine is None:
        raise ValueError(f"{body.name} has no engine")
    time = node_time(_world(state), body_id, at, duration)
    index = schedule(body, Maneuver(time))
    state.mark_dirty()
    return index


def _node_index(body: Body, node: Maneuver) -> int:
    for index, candidate in enumerate(body.maneuvers):
        if candidate is node:
            return index
    raise ValueError("that node no longer exists")


def set_node_dv(
    state: AppState, body_id: int, node: Maneuver, prograde: float, normal: float, radial: float
) -> Maneuver:
    """Replace `node` (found by identity) with one of the same time and new delta-v; returns it."""
    body = _test_particle(state, body_id)
    index = _node_index(body, node)
    new = Maneuver(node.time, float(prograde), float(normal), float(radial))
    body.maneuvers[index] = new
    state.mark_dirty()
    return new


def remove_node(state: AppState, body_id: int, node: Maneuver) -> None:
    body = _test_particle(state, body_id)
    del body.maneuvers[_node_index(body, node)]
    state.mark_dirty()


BELT_EDITABLE = ("name", "inner", "outer", "count", "max_e", "tilt", "spread", "color")
# fields that place the rocks; an edit that changes none of them keeps the rocks where they are
_BELT_ORBIT_FIELDS = ("inner", "outer", "count", "max_e", "tilt", "spread", "seed", "parent")


def _unique_belt_name(world: World) -> str:
    taken = {b.name for b in world.belts}
    n = len(world.belts) + 1
    while f"Belt {n}" in taken:
        n += 1
    return f"Belt {n}"


def add_belt(
    state: AppState,
    parent: int | tuple[int, int],
    inner: float,
    outer: float,
    count: int,
    max_e: float,
    tilt: float,
    spread: float,
    color: tuple[float, float, float],
) -> int:
    """Add a belt around a body (or a pair) and select it. Raises ValueError, nothing changed."""
    world = _world(state)
    belt = Belt(
        _unique_belt_name(world), parent, inner, outer, count, max_e, tilt, spread, tuple(color),
        seed=random.randrange(2**31),
    )
    belt_id = world.add_belt(belt)  # checks the parent and the total-rocks cap before changing
    select_belt(state, belt_id)
    state.mark_dirty()
    state.status = f"Added {belt.name}"
    return belt_id


def edit_belt(state: AppState, belt_id: int, **fields) -> None:
    """Change belt fields. Builds a new Belt from the same seed; a name or colour edit keeps the
    rocks' epoch (and their cache), any other edit regenerates them from the seed."""
    world = _world(state)
    unknown = set(fields) - set(BELT_EDITABLE)
    if unknown:
        raise ValueError(f"cannot edit belt field(s): {', '.join(sorted(unknown))}")
    row = next((k for k, b in enumerate(world.belts) if b.id == belt_id), None)
    if row is None:
        raise ValueError(f"no belt with id {belt_id}")
    old = world.belts[row]
    if "name" in fields and not str(fields["name"]).strip():
        raise ValueError("belt name must not be empty")
    if "color" in fields:
        fields["color"] = tuple(fields["color"])
    new = replace(old, **fields)  # runs Belt validation; init=False caches start empty
    total = sum(b.count for b in world.belts if b is not old) + new.count
    if total > MAX_TOTAL_ROCKS:
        raise ValueError(f"belts total {total:,} rocks; the limit is {MAX_TOTAL_ROCKS:,}")
    new.mu = old.mu
    if all(getattr(new, f) == getattr(old, f) for f in _BELT_ORBIT_FIELDS):
        # same rocks on the same orbits (a name or colour edit): keep the epoch so none jump
        new._epoch_time, new._m_epoch, new._cache = old._epoch_time, old._m_epoch, old._cache
    world.belts[row] = new
    state.mark_dirty()
    state.status = f"Updated {new.name}"


def remove_belt(state: AppState, belt_id: int) -> None:
    world = _world(state)
    try:
        belt = world.remove_belt(belt_id)
    except KeyError:
        raise ValueError(f"no belt with id {belt_id}") from None
    if state.selected_belt == belt_id:
        state.selected_belt = None
    state.mark_dirty()
    state.status = f"Removed {belt.name}"


def set_rings(state: AppState, body_id: int, rings: Rings | None) -> None:
    """Give a body rings (or None to remove them); rings inside the body are refused."""
    world = _world(state)
    body = world.get(body_id)
    if rings is not None and rings.inner < body.radius:
        raise ValueError(
            f"rings inner radius {rings.inner:g} m is inside {body.name} (radius {body.radius:g} m)"
        )
    body.rings = rings
    world.invalidate()
    state.mark_dirty()


def set_comet(state: AppState, body_id: int, on: bool) -> None:
    body = _world(state).get(body_id)
    if on and body.kind not in TEST_PARTICLE_KINDS:
        raise ValueError(f"{body.name}: only satellites and asteroids can be comets")
    body.comet = bool(on)
    _world(state).invalidate()
    state.mark_dirty()
