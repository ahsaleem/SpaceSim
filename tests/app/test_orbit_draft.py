import math

import pytest

from spacesim.app.orbit_draft import OrbitDraft
from spacesim.core.bodies import Body, schwarzschild_radius
from spacesim.core.units import M_EARTH, M_SUN, G
from spacesim.core.world import World

R_E = 6.371e6


@pytest.fixture
def earth_draft(sun_earth_moon_iss) -> OrbitDraft:
    w = sun_earth_moon_iss
    return OrbitDraft.for_parent(w, w.find("Earth").id, 1000.0)


def test_for_parent_uses_combined_mu_and_radius(earth_draft):
    assert earth_draft.mu == pytest.approx(G * (M_EARTH + 1000.0))
    assert earth_draft.parent_radius == R_E
    assert earth_draft.soi < float("inf")
    assert earth_draft.body_id is None


def test_e_change_raises_min_a_and_a_change_lowers_max_e(earth_draft):
    d = earth_draft
    d.set_a(7.0e6)
    assert d.max_e() == pytest.approx(1 - R_E / 7.0e6)
    assert d.set_e(0.5) is True and d.e == pytest.approx(d.max_e())
    d.set_a(1.0e7)
    assert d.set_e(0.2) is False
    assert d.min_a() == pytest.approx(R_E / 0.8)


def test_set_apoapsis_keeps_periapsis(earth_draft):
    d = earth_draft
    d.set_a(7.0e6)
    d.set_e(0.0)
    d.set_apoapsis(4.2164e7)
    assert d.elements().periapsis == pytest.approx(7.0e6)
    assert d.elements().apoapsis == pytest.approx(4.2164e7)


def test_set_periapsis_keeps_apoapsis(earth_draft):
    d = earth_draft
    d.set_a(2.0e7)
    d.set_e(0.0)
    d.set_periapsis(8.0e6)
    assert d.elements().periapsis == pytest.approx(8.0e6)
    assert d.elements().apoapsis == pytest.approx(2.0e7)


def test_periapsis_cannot_go_below_surface(earth_draft):
    assert earth_draft.set_periapsis(1.0) is True
    assert earth_draft.elements().periapsis >= R_E


def test_apoapsis_cannot_go_below_periapsis(earth_draft):
    earth_draft.set_a(1.0e7)
    earth_draft.set_e(0.0)
    assert earth_draft.set_apoapsis(1.0) is True
    assert earth_draft.elements().apoapsis >= earth_draft.elements().periapsis - 1e-6


@pytest.mark.parametrize("text", ["banana", "", "-5 km", "0 km", "1e400", "nan", "12 parsecs"])
def test_bad_text_never_raises_and_never_goes_inside_parent(earth_draft, text):
    before = earth_draft.a
    earth_draft.set_field_text("a", text)
    assert earth_draft.error and earth_draft.a == before
    assert earth_draft.elements().periapsis >= R_E


def test_bad_text_error_names_the_field(earth_draft):
    earth_draft.set_field_text("e", "banana")
    assert earth_draft.error.startswith("Eccentricity: ")


def test_units_accepted(earth_draft):
    earth_draft.set_field_text("a", "42164 km")
    assert earth_draft.a == pytest.approx(4.2164e7)
    assert earth_draft.error == ""
    earth_draft.set_field_text("i", "28.5")
    assert earth_draft.i == pytest.approx(math.radians(28.5))
    earth_draft.set_field_text("e", "0.25")
    assert earth_draft.e == pytest.approx(0.25)


def test_text_below_surface_is_clamped_with_message(earth_draft):
    earth_draft.set_field_text("a", "100 km")
    assert earth_draft.a >= R_E
    assert earth_draft.error.startswith("Semi-major axis limited to ")
    earth_draft.set_field_text("a", "42164 km")
    assert earth_draft.error == ""


def test_angles_wrap_and_inclination_clamps(earth_draft):
    earth_draft.set_angle("raan", math.radians(370))
    assert earth_draft.raan == pytest.approx(math.radians(10))
    assert earth_draft.set_angle("i", math.radians(200)) is True
    assert earth_draft.i == pytest.approx(math.pi)
    assert earth_draft.set_angle("i", -1.0) is True and earth_draft.i == 0.0


def test_readouts_geo(earth_draft):
    d = earth_draft
    d.set_a(4.2164e7)
    d.set_e(0.0)
    assert d.period == pytest.approx(86164, rel=1e-3)
    assert d.periapsis_altitude == pytest.approx(4.2164e7 - R_E)
    assert d.apoapsis_altitude == pytest.approx(4.2164e7 - R_E)
    assert d.speed_at_periapsis == pytest.approx(math.sqrt(d.mu / 4.2164e7))
    assert d.speed_at_apoapsis == pytest.approx(d.speed_at_periapsis)


def test_speeds_differ_on_eccentric_orbit(earth_draft):
    d = earth_draft
    d.set_a(2.0e7)
    d.set_e(0.5)
    assert d.speed_at_periapsis > d.speed_at_apoapsis
    assert d.speed_at_periapsis * 1.0e7 == pytest.approx(d.speed_at_apoapsis * 3.0e7)


def test_escape_warning(sun_earth_moon_iss):
    w = sun_earth_moon_iss
    d = OrbitDraft.for_parent(w, w.find("Moon").id, 1000.0)
    d.set_a(d.soi * 0.4)
    d.set_e(0.0)
    assert d.escapes is False
    d.set_a(d.soi * 2.0)
    assert d.escapes is True


def test_root_parent_never_escapes(sun_earth_moon_iss):
    w = sun_earth_moon_iss
    d = OrbitDraft.for_parent(w, w.find("Sun").id, 1000.0)
    d.set_a(1.0e12)
    assert d.escapes is False


def test_black_hole_minimum_is_three_schwarzschild_radii():
    w = World()
    mass = 10 * M_SUN
    bh = w.add(Body("BH", "black_hole", mass), [0, 0, 0], [0, 0, 0])
    d = OrbitDraft.for_parent(w, bh, 1.0)
    r_s = schwarzschild_radius(mass)
    assert d.parent_radius == pytest.approx(3 * r_s)
    d.set_e(0.0)
    d.set_a(r_s)
    assert d.a >= 3 * r_s
    assert d.elements().periapsis >= 3 * r_s


def test_for_parent_accepts_existing_elements(sun_earth_moon_iss):
    from spacesim.core.kepler import OrbitalElements

    w = sun_earth_moon_iss
    el = OrbitalElements.from_a(1.0e7, 0.3, 0.5, 1.0, 2.0, 3.0)
    d = OrbitDraft.for_parent(w, w.find("Earth").id, 1000.0, el, body_id=w.find("ISS").id)
    assert d.a == pytest.approx(1.0e7) and d.e == pytest.approx(0.3)
    assert (d.i, d.raan, d.argp, d.nu) == pytest.approx((0.5, 1.0, 2.0, 3.0))
    assert d.body_id == w.find("ISS").id


def test_draft_invalid_after_parent_or_body_removed(sun_earth_moon_iss):
    w = sun_earth_moon_iss
    d = OrbitDraft.for_parent(w, w.find("Moon").id, 1000.0)
    assert d.is_valid_in(w) is True
    w.remove(w.find("Moon").id)
    assert d.is_valid_in(w) is False


def test_draft_invalid_after_edited_body_removed(sun_earth_moon_iss):
    w = sun_earth_moon_iss
    iss = w.find("ISS").id
    d = OrbitDraft.for_parent(w, w.find("Earth").id, 1000.0, body_id=iss)
    assert d.is_valid_in(w) is True
    w.remove(iss)
    assert d.is_valid_in(w) is False


def test_draft_invalid_when_parent_is_not_massive(sun_earth_moon_iss):
    w = sun_earth_moon_iss
    d = OrbitDraft.for_parent(w, w.find("Earth").id, 1000.0)
    w.set_mass(w.find("Earth").id, 0.0)
    assert d.is_valid_in(w) is False


def test_black_hole_parent_is_flagged_for_altitude_labels():
    from pathlib import Path

    from spacesim.core.scenario import load_scenario

    sc = load_scenario(Path("scenarios/black_hole_flyby.toml"))
    world = sc.simulation.world
    bh = next(b for b in world.bodies if b.kind.value == "black_hole")
    assert OrbitDraft.for_parent(world, bh.id, 1.0).above_isco
    ember = world.find("Ember")
    assert not OrbitDraft.for_parent(world, ember.id, 1.0).above_isco


@pytest.mark.parametrize("a", [7.0e6, 3.844e8, 1.5e11, 2.0e12])
def test_field_text_round_trips_through_set_field_text(earth_draft, a):
    d = earth_draft
    d.set_a(a)
    d.set_e(0.01)
    for name in ("a", "e", "i", "raan", "argp", "nu"):
        text = d.field_text(name)
        assert "," not in text
        before = getattr(d, name)
        assert d.set_field_text(name, text) is True
        assert d.error == ""
        assert getattr(d, name) == pytest.approx(before, rel=1e-2, abs=1e-3)


def test_failed_field_text_reports_false(earth_draft):
    assert earth_draft.set_field_text("a", "banana") is False
    assert earth_draft.error
