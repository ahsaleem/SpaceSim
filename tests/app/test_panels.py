import math

import pytest

from spacesim.app import commands, panels


def test_parse_elements_accepts_units():
    el = panels.parse_elements(["7000 km", "0.1", "90 deg", "0", "0 deg", "180 deg"])
    assert el.a == pytest.approx(7.0e6) and el.e == 0.1
    assert el.i == pytest.approx(math.pi / 2) and el.nu == pytest.approx(math.pi)


def test_parse_elements_reports_field_on_bad_input():
    with pytest.raises(ValueError, match="^e:"):
        panels.parse_elements(["7000 km", "abc", "0", "0", "0", "0"])
    with pytest.raises(ValueError, match="^a:"):
        panels.parse_elements(["7000 parsecs", "0", "0", "0", "0", "0"])


def test_parse_elements_rejects_inconsistent_orbit():
    with pytest.raises(ValueError, match="inconsistent"):
        panels.parse_elements(["7000 km", "1.5", "0", "0", "0", "0"])


def _state(path="scenarios/earth_moon.toml"):
    from pathlib import Path

    from spacesim.app.state import AppState
    from spacesim.core.scenario import load_scenario
    from spacesim.render.camera import OrbitCamera
    from spacesim.render.renderer import RenderOptions
    from spacesim.render.trails import Trails

    return AppState(load_scenario(path), Path(path), OrbitCamera(), RenderOptions(), Trails())


def test_edit_buffer_is_stale_after_scenario_change():
    s = _state()
    body = s.scenario.simulation.world.find("Moon")
    el = commands.parent_elements(s, body.id)
    panels._fill_buffer(s, body.id, el)
    assert not panels.buffer_is_stale(s, body.id)
    s.scenario = _state().scenario  # same body ids, new world
    assert panels.buffer_is_stale(s, body.id)


def test_default_parent_skips_light_bodies():
    s = _state()
    world = s.scenario.simulation.world
    massive = [b.id for b in world.bodies if b.is_massive]
    s.selected_id = world.find("ISS").id
    assert massive[panels.default_parent(s, massive)] == world.find("Earth").id
    s.selected_id = world.find("Moon").id
    assert massive[panels.default_parent(s, massive)] == world.find("Moon").id
