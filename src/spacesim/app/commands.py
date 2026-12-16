"""App commands: everything the panels and viewport do that is not drawing (no imgui, no GL)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from spacesim.app.state import AppState
from spacesim.core.bodies import Body, BodyKind
from spacesim.core.collisions import CollisionEvent
from spacesim.core.kepler import OrbitalElements, elements_to_state, state_to_elements
from spacesim.core.scenario import ScenarioError, load_scenario, save_scenario
from spacesim.core.units import G
from spacesim.core.world import World
from spacesim.render.camera import project_to_screen
from spacesim.render.geometry import ray_sphere_pick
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


def toggle_pause(state: AppState) -> None:
    sim = state.scenario.simulation
    sim.paused = not sim.paused


def select(state: AppState, body_id: int | None) -> None:
    state.selected_id = body_id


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


def _place_relative(state: AppState, body_id: int, parent_id: int, el: OrbitalElements) -> None:
    world = _world(state)
    mu = G * (world.get(parent_id).mass + world.get(body_id).mass)
    dr, dv = elements_to_state(mu, el)
    pi, bi = world.index_of(parent_id), world.index_of(body_id)
    world.pos[bi] = world.pos[pi] + dr
    world.vel[bi] = world.vel[pi] + dv
    world.invalidate()


def _require_massive(world: World, parent_id: int) -> None:
    parent = world.get(parent_id)
    if not parent.is_massive:
        raise ValueError(
            f"parent '{parent.name}' is too light to orbit; "
            "pick a star, planet, moon or black hole"
        )


def parent_elements(state: AppState, body_id: int) -> OrbitalElements | None:
    """Elements of a body relative to its parent (the frame apply_elements uses), or None."""
    world = _world(state)
    body = world.get(body_id)
    if body.parent_id is None or body.parent_id not in _ids(world):
        return None
    parent = world.get(body.parent_id)
    i, j = world.index_of(body_id), world.index_of(parent.id)
    mu = G * (parent.mass + body.mass)
    return state_to_elements(mu, world.pos[i] - world.pos[j], world.vel[i] - world.vel[j])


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
    state.mark_dirty()
    state.status = f"Added {body.name}"
    return body_id


def apply_elements(state: AppState, body_id: int, el: OrbitalElements) -> None:
    """Re-place an existing body on `el` around its parent, using the parent's current state."""
    body = _world(state).get(body_id)
    if body.parent_id is None or body.parent_id not in _ids(_world(state)):
        raise ValueError(f"{body.name} has no parent to orbit")
    _require_massive(_world(state), body.parent_id)
    _place_relative(state, body_id, body.parent_id, el)
    state.mark_dirty()
    state.status = f"Updated orbit of {body.name}"


def open_scenario(state: AppState, path: Path) -> bool:
    """Replace the scenario with the file at `path`; on failure change nothing but the status."""
    try:
        scenario = load_scenario(path)
    except (ScenarioError, OSError) as err:
        state.status = f"Could not open {path.name}: {err}"
        return False
    scenario.simulation.time_warp = state.scenario.simulation.time_warp
    state.scenario = scenario
    state.trails = Trails()  # an old Trails would stop recording if world time went backwards
    state.selected_id = None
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


def event_text(event: CollisionEvent) -> str:
    return f"{event.absorbed_name} collided with {event.absorber_name}"


def remove_body(state: AppState, body_id: int) -> None:
    world = _world(state)
    body = world.get(body_id)
    if state.camera.target_id == body_id and body.parent_id is not None:
        focus(state, body.parent_id)
    world.remove(body_id)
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

    target = state.camera.target_id
    if target is not None and target not in live:
        for event in new_events:  # follow the target through (possibly chained) absorptions
            if event.absorbed_id == target:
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
