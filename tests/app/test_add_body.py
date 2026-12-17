from pathlib import Path

import numpy as np
import pytest

from spacesim.app import commands
from spacesim.app.add_body import (
    KIND_DEFAULTS,
    MASS_UNITS,
    RADIUS_UNITS,
    AddBodyDraft,
    default_parent,
    parse_amount,
)
from spacesim.app.state import AppState
from spacesim.core.bodies import Body, BodyKind
from spacesim.core.hierarchy import osculating_elements
from spacesim.core.scenario import Scenario
from spacesim.core.simulation import Simulation
from spacesim.core.units import AU, M_EARTH, M_MOON, M_SUN
from spacesim.core.world import World
from spacesim.render.camera import OrbitCamera
from spacesim.render.renderer import RenderOptions
from spacesim.render.trails import Trails


def _state_for(world: World) -> AppState:
    sc = Scenario(name="t", description="", simulation=Simulation(world))
    return AppState(sc, Path("t.toml"), OrbitCamera(), RenderOptions(), Trails())


def _empty_state() -> AppState:
    return _state_for(World())


@pytest.fixture
def s(sun_earth_moon_iss):
    return _state_for(sun_earth_moon_iss)


def _id(s, name):
    return s.scenario.simulation.world.find(name).id


def test_kind_defaults_values():
    assert KIND_DEFAULTS[BodyKind.PLANET].mass == M_EARTH
    assert KIND_DEFAULTS[BodyKind.MOON].radius == 1.7374e6
    assert KIND_DEFAULTS[BodyKind.SATELLITE].mass == 1000
    assert KIND_DEFAULTS[BodyKind.ASTEROID].radius == 5e3
    assert KIND_DEFAULTS[BodyKind.STAR].mass == M_SUN
    assert KIND_DEFAULTS[BodyKind.BLACK_HOLE].mass == 10 * M_SUN
    assert KIND_DEFAULTS[BodyKind.BLACK_HOLE].radius == 0
    assert MASS_UNITS["Moon masses"] == M_MOON and RADIUS_UNITS["km"] == 1e3


def test_planet_defaults_go_around_the_sun_outside_existing_children(s):
    world = s.scenario.simulation.world
    d = AddBodyDraft.new(s, BodyKind.PLANET)
    assert d.parent_id == _id(s, "Sun")
    earth = _id(s, "Earth")
    _, el = osculating_elements(world, earth)
    assert d.orbit.a == pytest.approx(1.5 * el.apoapsis, rel=1e-6)
    assert d.orbit.e == 0


def test_planet_around_childless_star_uses_one_au():
    w = World()
    w.add(Body("Sun", "star", M_SUN, 6.957e8), [0, 0, 0], [0, 0, 0])
    d = AddBodyDraft.new(_state_for(w), BodyKind.PLANET)
    assert d.orbit.a == pytest.approx(AU)


def test_moon_defaults_to_selected_planet(s):
    s.selected_id = _id(s, "Earth")
    assert default_parent(s.scenario.simulation.world, BodyKind.MOON, s.selected_id) == _id(
        s, "Earth"
    )
    d = AddBodyDraft.new(s, BodyKind.MOON)
    assert d.parent_id == _id(s, "Earth")
    assert d.orbit.a >= 1.5 * 3.844e8 * 0.99  # outside the existing Moon


def test_moon_without_planet_selection_takes_first_planet(s):
    s.selected_id = _id(s, "Sun")
    assert default_parent(s.scenario.simulation.world, BodyKind.MOON, s.selected_id) == _id(
        s, "Earth"
    )


def test_satellite_defaults_to_400km(s):
    s.selected_id = _id(s, "Earth")
    d = AddBodyDraft.new(s, BodyKind.SATELLITE)
    assert d.parent_id == _id(s, "Earth")
    assert d.orbit.a == pytest.approx(6.371e6 + 400e3)


def test_satellite_ignores_light_selection(s):
    world = s.scenario.simulation.world
    assert default_parent(world, BodyKind.SATELLITE, _id(s, "ISS")) == _id(s, "Earth")


def test_asteroid_defaults_to_belt(s):
    d = AddBodyDraft.new(s, BodyKind.ASTEROID)
    assert d.parent_id == _id(s, "Sun")
    assert d.orbit.a == pytest.approx(2.7 * AU)


def test_star_and_black_hole_have_no_parent(s):
    for kind in (BodyKind.STAR, BodyKind.BLACK_HOLE):
        d = AddBodyDraft.new(s, kind)
        assert d.parent_id is None and d.orbit is None


def test_switching_kind_refills_defaults_and_names_uniquely(s):
    d = AddBodyDraft.new(s, BodyKind.PLANET)
    assert d.name == "Planet" and d.mass == M_EARTH
    commands.add_body(s, d.build_body(), d.parent_id, d.orbit.elements())
    d.set_kind(s, BodyKind.PLANET)
    assert d.name == "Planet 2"
    d.set_kind(s, BodyKind.SATELLITE)
    assert d.name == "Satellite" and d.mass == 1000 and d.radius == 5


def test_empty_world_only_free_placement():
    s = _empty_state()
    d = AddBodyDraft.new(s, BodyKind.PLANET)
    assert d.parent_id is None and d.orbit is None


def test_set_parent_builds_or_drops_orbit(s):
    d = AddBodyDraft.new(s, BodyKind.STAR)
    d.set_parent(s, _id(s, "Earth"))
    assert d.orbit is not None and d.orbit.parent_id == _id(s, "Earth")
    d.set_parent(s, None)
    assert d.orbit is None


def test_parse_amount():
    assert parse_amount("2", MASS_UNITS, "Moon masses", "kg") == 2 * M_MOON
    assert parse_amount("3 kg", MASS_UNITS, "Moon masses", "kg") == 3
    with pytest.raises(ValueError):
        parse_amount("abc", MASS_UNITS, "kg", "kg")


def test_add_body_free_places_relative_to_camera_target(s):
    world = s.scenario.simulation.world
    earth = _id(s, "Earth")
    commands.focus(s, earth)
    row = world.index_of(earth)
    bid = commands.add_body_free(
        s, Body("Rock", "asteroid", 1e15, 5e3), np.array([1e7, 0, 0]), np.array([0, 100.0, 0])
    )
    r = world.index_of(bid)
    assert np.allclose(world.pos[r], world.pos[row] + [1e7, 0, 0])
    assert np.allclose(world.vel[r], world.vel[row] + [0, 100.0, 0])
    assert world.get(bid).parent_id is None


def test_add_body_free_without_target_uses_origin():
    s = _empty_state()
    bid = commands.add_body_free(s, Body("A", "planet", M_EARTH, 6e6), [5.0, 0, 0], [0, 1.0, 0])
    w = s.scenario.simulation.world
    assert np.allclose(w.pos[w.index_of(bid)], [5.0, 0, 0])


def test_add_marks_dirty_and_selects_without_moving_camera(s):
    commands.focus(s, _id(s, "Earth"))
    cam = (s.camera.target_id, s.camera.distance)
    s.dirty = False
    bid = commands.add_body_free(s, Body("Rock", "asteroid", 1e15, 5e3), [1e7, 0, 0], [0, 0, 0])
    assert s.dirty and s.selected_id == bid
    assert (s.camera.target_id, s.camera.distance) == cam


def test_display_units_per_kind():
    from spacesim.app.add_body import display_units

    assert display_units(BodyKind.STAR) == ("Sun masses", "Sun radii")
    assert display_units(BodyKind.SATELLITE) == ("kg", "m")
    assert display_units(BodyKind.PLANET) == ("Earth masses", "Earth radii")
    assert display_units(BodyKind.MOON) == ("Moon masses", "km")
    assert display_units(BodyKind.BLACK_HOLE)[0] == "Sun masses"


def test_parse_amount_negative_one_is_a_value():
    assert parse_amount("-1", MASS_UNITS, "kg", "kg") == -1.0


def test_free_vector_parses_units():
    from spacesim.app.add_body import parse_vector

    assert list(parse_vector(["1 AU", "2", "3 km"], "km")) == [AU, 2e3, 3e3]
    assert list(parse_vector(["5 km/s", "0", "100 m/s"], "km/s")) == [5e3, 0, 100]
    with pytest.raises(ValueError):
        parse_vector(["x", "0", "0"], "km")


def test_central_from_text_reads_units_and_validates():
    import pytest

    from spacesim.app.add_body import central_from_text

    c = central_from_text("Mars", "0.107", "Earth masses", "3389.5 km", "km", "24.6 h", "mars.jpg")
    assert c.name == "Mars" and c.texture == "mars.jpg"
    assert c.mass == pytest.approx(0.107 * 5.972e24, rel=1e-3)
    assert c.radius == pytest.approx(3.3895e6) and c.rotation_period == pytest.approx(24.6 * 3600)
    assert central_from_text("X", "1", "kg", "1", "m", "0", None).rotation_period == 0.0
    assert central_from_text("X", "1", "kg", "1", "m", "2 d", None).rotation_period == 2 * 86400
    for bad in (("", "1", "1", "0"), ("X", "0", "1", "0"), ("X", "1", "-1", "0"), ("X", "1", "1", "-3")):
        with pytest.raises(ValueError):
            central_from_text(bad[0], bad[1], "kg", bad[2], "m", bad[3], None)


def test_non_finite_amounts_give_readable_errors():
    from spacesim.app.add_body import MASS_UNITS, central_from_text, parse_amount

    with pytest.raises(ValueError, match="finite"):
        central_from_text("X", "1", "kg", "1", "m", "nan", None)
    with pytest.raises(ValueError, match="finite"):
        central_from_text("X", "inf", "kg", "1", "m", "0", None)
    with pytest.raises(ValueError, match="finite"):
        parse_amount("nan", MASS_UNITS, "kg", "kg")


def _hole_world(radius: float = 0.0) -> World:
    w = World()
    w.add(Body("Hole", BodyKind.BLACK_HOLE, 10 * M_SUN, radius), np.zeros(3), np.zeros(3))
    return w


@pytest.mark.parametrize("kind", [BodyKind.MOON, BodyKind.SATELLITE, BodyKind.PLANET])
def test_default_orbit_around_zero_radius_black_hole_is_valid(kind):
    state = _state_for(_hole_world())
    draft = AddBodyDraft.new(state, BodyKind.PLANET)
    draft.set_kind(state, kind)
    draft.set_parent(state, state.scenario.simulation.world.bodies[0].id)
    assert draft.orbit is not None and draft.orbit.a > 0
    assert draft.validate(state) == ""


def test_moon_around_zero_radius_planet_is_valid():
    w = World()
    w.add(Body("Ghost", BodyKind.PLANET, M_EARTH, 0.0), np.zeros(3), np.zeros(3))
    state = _state_for(w)
    draft = AddBodyDraft.new(state, BodyKind.MOON)
    assert draft.orbit is not None and draft.orbit.a > 0


def test_stale_parent_is_replaced_and_refresh_does_not_raise(s):
    world = s.scenario.simulation.world
    draft = AddBodyDraft.new(s, BodyKind.SATELLITE)
    draft.set_parent(s, world.find("Moon").id)
    commands.remove_body(s, world.find("Moon").id)
    draft.refresh_orbit(s)  # must not raise
    draft.ensure_parent(s)
    assert draft.parent_id is None or world.get(draft.parent_id) is not None
    assert draft.validate(s) == ""


def test_parse_day_length_defaults_to_days_and_accepts_units():
    from spacesim.app.add_body import parse_day_length

    assert parse_day_length("1") == 86400.0
    assert parse_day_length("0") == 0.0
    assert parse_day_length("24 h") == 86400.0
    assert parse_day_length("3600 s") == 3600.0
    assert parse_day_length(" 0.5 d ") == 43200.0


@pytest.mark.parametrize("bad", ["", "soon", "-1", "-2 h", "nan", "inf", "1 km", "1e400"])
def test_parse_day_length_rejects_garbage_readably(bad):
    from spacesim.app.add_body import parse_day_length

    with pytest.raises(ValueError, match="[Dd]ay length"):
        parse_day_length(bad)


def test_central_from_text_day_defaults_to_days():
    from spacesim.app.add_body import central_from_text

    c = central_from_text("X", "1", "kg", "1", "m", "1.5", None)
    assert c.rotation_period == 1.5 * 86400


def test_field_errors_are_per_field_and_block_add():
    from spacesim.app.add_body import FieldErrors

    errs = FieldErrors()
    errs.set("Mass", "bad mass")
    errs.set("Radius", "")  # a good radius must not clear the mass error
    assert errs.first() == "bad mass"
    errs.set("Mass", "")
    assert errs.first() == ""


def test_parse_physics_value_accepts_numbers_and_drag_unit():
    from spacesim.app.add_body import parse_physics_value

    assert parse_physics_value("j2", "0.00108263") == 0.00108263
    assert parse_physics_value("drag", " 0.01 ") == 0.01
    assert parse_physics_value("drag", "0.01 m^2/kg") == 0.01
    assert parse_physics_value("drag", "2m^2/kg") == 2.0


@pytest.mark.parametrize(
    ("field", "bad", "message"),
    [("j2", "abc", "J2 must be a number"), ("j2", "", "J2 must be a number"),
     ("j2", "nan", "J2 must be a number"), ("j2", "0.01 m^2/kg", "J2 must be a number"),
     ("drag", "abc", "Drag must be a number in m^2/kg"),
     ("drag", "inf m^2/kg", "Drag must be a number in m^2/kg"),
     ("drag", "m^2/kg", "Drag must be a number in m^2/kg")],
)
def test_parse_physics_value_rejects_readably(field, bad, message):
    from spacesim.app.add_body import parse_physics_value

    with pytest.raises(ValueError) as info:
        parse_physics_value(field, bad)
    assert str(info.value) == message
