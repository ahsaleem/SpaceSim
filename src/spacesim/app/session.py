"""Session-level actions: reset to start, new simulation, naming (no imgui, no GL)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Literal

from spacesim.app import commands
from spacesim.app.state import AppState, Pending
from spacesim.core.bodies import EARTH_J2, Body, BodyKind
from spacesim.core.scenario import Scenario, load_scenario, loads_scenario
from spacesim.core.simulation import Simulation
from spacesim.core.units import M_EARTH
from spacesim.core.world import World
from spacesim.paths import SCENARIO_DIR
from spacesim.render.trails import Trails


class Template(StrEnum):
    EMPTY = "empty"
    SINGLE_PLANET = "single_planet"
    EARTH_MOON = "earth_moon"
    SOLAR_SYSTEM = "solar_system"


@dataclass
class CentralBody:
    name: str = "Earth"
    mass: float = M_EARTH
    radius: float = 6.371e6
    rotation_period: float = 86164.1
    texture: str | None = "earth_day.jpg"
    j2: float = EARTH_J2
    atmosphere: bool = True


def is_bundled(path: Path | None) -> bool:
    """True for a path inside the bundled scenario directory."""
    if path is None:
        return False
    return Path(path).resolve().is_relative_to(SCENARIO_DIR.resolve())


def unique_name(world: World, base: str) -> str:
    """`base`, else "base 2", "base 3", ... whichever is not yet a body name."""
    taken = {b.name for b in world.bodies}
    if base not in taken:
        return base
    n = 2
    while f"{base} {n}" in taken:
        n += 1
    return f"{base} {n}"


def _install(state: AppState, scenario: Scenario, path: Path | None) -> None:
    """Make `scenario` current: fresh trails/selection, carried time warp, new clean snapshot."""
    scenario.simulation.time_warp = state.scenario.simulation.time_warp
    state.scenario = scenario
    state.scenario_path = path
    # an old Trails would stop recording if world time went backwards
    state.trails = Trails(state.options.trail_length)
    state.selected_id = None
    state.selected_belt = None
    commands.end_edit(state)  # body ids restart with the new world
    state.seen_events = 0
    state.take_snapshot()


def reset_to_start(state: AppState) -> None:
    """Rebuild the scenario from the snapshot (never the file); keep warp and camera framing."""
    old = state.scenario.simulation.world
    target = old.get(state.camera.target_id).name if state.camera.target_id in _ids(old) else None
    selected = old.get(state.selected_id).name if state.selected_id in _ids(old) else None
    scenario = loads_scenario(state.snapshot)
    _install(state, scenario, state.scenario_path)
    world = scenario.simulation.world
    body = world.find(target) if target is not None else None
    if body is not None:
        state.camera.target_id = body.id
    else:
        commands.focus_default(state)
    sel = world.find(selected) if selected is not None else None
    state.selected_id = sel.id if sel is not None else None
    state.status = "Reset to start"


def _ids(world: World) -> set[int]:
    return {b.id for b in world.bodies}


def apply_settings(
    state: AppState,
    name: str,
    max_dt: float,
    max_substeps: int,
    start_paused: bool,
    pause_before_burn: bool,
    perturbations: bool,
) -> None:
    """Apply the Settings dialog. Raises ValueError naming the field; on error nothing changes."""
    name = name.strip()
    if not name:
        raise ValueError("name must not be empty")
    if not max_dt > 0:
        raise ValueError(f"max step must be > 0, got {max_dt}")
    if max_substeps < 1:
        raise ValueError(f"max substeps must be >= 1, got {max_substeps}")
    sim = state.scenario.simulation
    state.scenario.name = name
    sim.max_dt = max_dt
    sim.max_substeps = max_substeps
    sim.pause_before_burn = pause_before_burn
    sim.perturbations = perturbations
    state.scenario.start_paused = start_paused
    state.mark_dirty()


def new_simulation(
    state: AppState, template: Template, name: str, central: CentralBody | None = None
) -> None:
    if template is Template.EARTH_MOON or template is Template.SOLAR_SYSTEM:
        scenario = load_scenario(SCENARIO_DIR / f"{template.value}.toml")
        scenario.name = name
    else:
        world = World()
        if template is Template.SINGLE_PLANET:
            c = central or CentralBody()
            world.add(
                Body(
                    c.name,
                    BodyKind.PLANET,
                    c.mass,
                    radius=c.radius,
                    texture=c.texture,
                    rotation_period=c.rotation_period,
                    j2=c.j2,
                    atmosphere=c.atmosphere,
                ),
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            )
        scenario = Scenario(name=name, description="", simulation=Simulation(world))
    _install(state, scenario, None)
    commands.focus_default(state)
    state.status = f"New simulation: {name}"


def request(state: AppState, action: Pending) -> bool:
    """True if `action` may run now; with unsaved changes it is held in `state.pending` instead."""
    if not state.dirty:
        return True
    state.pending = action
    return False


def resolve(
    state: AppState, choice: Literal["save", "discard", "cancel"], save_fn: Callable[[AppState], None]
) -> Pending | None:
    """Apply the prompt's answer; returns the action to run now, if any. Clears `state.pending`."""
    action, state.pending = state.pending, None
    if choice == "cancel":
        return None
    if choice == "save":
        save_fn(state)
        return action if not state.dirty else None
    return action
