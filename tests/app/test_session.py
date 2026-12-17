from pathlib import Path

from spacesim.app import commands, session
from spacesim.app.session import Pending
from spacesim.app.state import AppState
from spacesim.core.bodies import Body, BodyKind
from spacesim.core.kepler import OrbitalElements
from spacesim.core.scenario import load_scenario
from spacesim.paths import SCENARIO_DIR
from spacesim.render.camera import OrbitCamera
from spacesim.render.renderer import RenderOptions
from spacesim.render.trails import Trails


def _state(path=SCENARIO_DIR / "earth_moon.toml"):
    s = AppState(load_scenario(path), Path(path), OrbitCamera(), RenderOptions(), Trails())
    s.take_snapshot()
    commands.focus_default(s)
    return s


def _id(s, name):
    return s.scenario.simulation.world.find(name).id


def test_reset_restores_snapshot_not_file(tmp_path):
    src = tmp_path / "x.toml"
    src.write_text((SCENARIO_DIR / "earth_moon.toml").read_text(encoding="utf-8"), encoding="utf-8")
    s = _state(src)
    src.unlink()
    t0 = s.scenario.simulation.world.time
    s.scenario.simulation.advance(0.1)
    commands.remove_body(s, _id(s, "Moon"))
    assert s.dirty
    session.reset_to_start(s)
    assert s.scenario.simulation.world.find("Moon") is not None
    assert s.scenario.simulation.world.time == t0 and not s.dirty


def test_reset_on_unsaved_new_empty_simulation():
    s = _state()
    session.new_simulation(s, session.Template.EMPTY, "Blank")
    session.reset_to_start(s)
    assert len(s.scenario.simulation.world) == 0 and s.camera.target_id is None


def test_reset_keeps_focus_by_name_and_warp():
    s = _state()
    commands.focus(s, _id(s, "Moon"))
    s.scenario.simulation.time_warp = 1e4
    session.reset_to_start(s)
    assert s.camera.target_id == _id(s, "Moon") and s.scenario.simulation.time_warp == 1e4


def test_reset_drops_focus_of_body_missing_from_snapshot():
    s = _state()
    commands.add_body(
        s,
        Body("Sat", BodyKind.SATELLITE, 1.0),
        _id(s, "Earth"),
        OrbitalElements(7e6, 0.0, 0.0, 0.0, 0.0, 0.0),
    )
    commands.focus(s, _id(s, "Sat"))
    session.reset_to_start(s)
    assert s.camera.target_id == _id(s, "Earth") and s.selected_id is None


def test_save_takes_snapshot_and_clears_dirty(tmp_path):
    s = _state()
    commands.remove_body(s, _id(s, "Moon"))
    assert s.dirty
    commands.save_scenario_as(s, tmp_path / "out.toml")
    assert not s.dirty and 'name = "Moon"' not in s.snapshot


def test_open_takes_snapshot():
    s = _state()
    commands.remove_body(s, _id(s, "Moon"))
    assert commands.open_scenario(s, SCENARIO_DIR / "earth_moon.toml")
    assert not s.dirty and 'name = "Moon"' in s.snapshot


def test_add_and_apply_elements_mark_dirty():
    s = _state()
    el = commands.parent_elements(s, _id(s, "Moon"))
    commands.apply_elements(s, _id(s, "Moon"), el)
    assert s.dirty


def test_is_bundled():
    assert session.is_bundled(SCENARIO_DIR / "earth_moon.toml")
    assert not session.is_bundled(Path("elsewhere/earth_moon.toml"))
    assert not session.is_bundled(None)


def test_unique_name():
    s = _state()
    world = s.scenario.simulation.world
    assert session.unique_name(world, "Satellite") == "Satellite"
    assert session.unique_name(world, "Moon") == "Moon 2"
    world.add(Body("Moon 2", BodyKind.MOON, 1.0), [0, 0, 0], [0, 0, 0])
    assert session.unique_name(world, "Moon") == "Moon 3"


def test_new_single_planet_uses_central_body():
    s = _state()
    session.new_simulation(
        s,
        session.Template.SINGLE_PLANET,
        "Mars only",
        session.CentralBody("Mars", 6.417e23, 3.3895e6, 88642.0, None),
    )
    (b,) = s.scenario.simulation.world.bodies
    assert (b.name, b.mass, b.kind) == ("Mars", 6.417e23, BodyKind.PLANET)
    assert s.scenario_path is None and not s.dirty
    assert s.scenario.name == "Mars only" and s.camera.target_id == b.id


def test_new_from_bundled_template():
    s = _state()
    session.new_simulation(s, session.Template.SOLAR_SYSTEM, "Mine")
    assert s.scenario_path is None and s.scenario.name == "Mine"
    assert s.scenario.simulation.world.find("Jupiter") is not None


def test_apply_settings_validates_and_applies():
    import pytest

    s = _state()
    sim = s.scenario.simulation
    s.dirty = False
    session.apply_settings(s, "Renamed", 5.0, 100, True, False, True)
    assert (s.scenario.name, sim.max_dt, sim.max_substeps) == ("Renamed", 5.0, 100)
    assert s.scenario.start_paused and s.dirty
    with pytest.raises(ValueError, match="max step"):
        session.apply_settings(s, "x", 0.0, 100, False, False, True)
    with pytest.raises(ValueError, match="max substeps"):
        session.apply_settings(s, "x", 5.0, 0, False, False, True)
    with pytest.raises(ValueError, match="name"):
        session.apply_settings(s, "  ", 5.0, 100, False, False, True)
    assert sim.max_dt == 5.0 and s.scenario.name == "Renamed"  # failures change nothing


def test_apply_settings_sets_pause_before_burn():
    s = _state()
    session.apply_settings(s, "N", 10.0, 500, False, True, True)
    assert s.scenario.simulation.pause_before_burn
    session.apply_settings(s, "N", 10.0, 500, False, False, True)
    assert not s.scenario.simulation.pause_before_burn


def test_start_paused_survives_save_load_and_new_and_reset():
    from spacesim.core.scenario import dumps_scenario, loads_scenario

    s = _state()
    session.apply_settings(s, "P", 10.0, 500, True, False, True)
    again = loads_scenario(dumps_scenario(s.scenario))
    assert again.start_paused and again.simulation.paused
    assert "start_paused" not in dumps_scenario(_state().scenario)
    s.take_snapshot()
    s.scenario.simulation.paused = False
    session.reset_to_start(s)
    assert s.scenario.simulation.paused


def _dirty_state():
    s = _state()
    s.mark_dirty()
    return s


def test_request_runs_immediately_when_clean():
    s = _state()
    assert session.request(s, Pending.NEW) is True
    assert s.pending is None


def test_request_defers_when_dirty_and_discard_returns_action():
    s = _dirty_state()
    assert session.request(s, Pending.QUIT) is False
    assert s.pending is Pending.QUIT
    assert session.resolve(s, "discard", lambda st: None) is Pending.QUIT
    assert s.pending is None


def test_save_choice_returns_action_only_if_save_succeeded():
    s = _dirty_state()
    session.request(s, Pending.OPEN)
    assert session.resolve(s, "save", lambda st: None) is None  # Save As cancelled: still dirty
    assert s.pending is None
    session.request(s, Pending.OPEN)
    assert session.resolve(s, "save", lambda st: st.take_snapshot()) is Pending.OPEN


def test_cancel_returns_none_and_clears_pending():
    s = _dirty_state()
    session.request(s, Pending.NEW)
    assert session.resolve(s, "cancel", lambda st: None) is None
    assert s.pending is None and s.dirty


def test_single_planet_template_earth_physics():
    from spacesim.core.bodies import EARTH_J2

    s = _state()
    session.new_simulation(s, session.Template.SINGLE_PLANET, "Earth only")
    (b,) = s.scenario.simulation.world.bodies
    assert b.j2 == EARTH_J2 and b.atmosphere is True


def test_custom_central_body_has_no_j2():
    from spacesim.app.add_body import central_from_text

    c = central_from_text("Mars", "6.417e23", "kg", "3389.5", "km", "1.03", None)
    assert c.j2 == 0.0 and c.atmosphere is False
    earth = central_from_text("Earth", "1", "Earth masses", "1", "km", "1", None)
    assert earth.j2 > 0 and earth.atmosphere is True


def test_settings_toggle_perturbations_invalidates():
    s = _state()
    sim = s.scenario.simulation
    _ = sim.world.j2  # warm the cache
    assert sim.perturbations
    s.dirty = False
    session.apply_settings(s, "N", 10.0, 500, False, False, False)
    assert not sim.perturbations and s.dirty
    assert not sim.world._arrays  # cached accelerations dropped
    session.apply_settings(s, "N", 10.0, 500, False, False, True)
    assert sim.perturbations
