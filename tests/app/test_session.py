from pathlib import Path

from spacesim.app import commands, session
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
