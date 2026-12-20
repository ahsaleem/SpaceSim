import math
import pathlib
from datetime import UTC, datetime

import numpy as np
import pytest

from spacesim.core.hierarchy import find_primary
from spacesim.core.scenario import ScenarioError, dumps_scenario, load_scenario, loads_scenario
from spacesim.core.units import AU
from spacesim.paths import SCENARIO_DIR

MINI = '''
name = "mini"
[[body]]
name = "Moonlet"
kind = "satellite"
mass = 1
radius = "1 m"
parent = "Earth"
orbit = { a = "7000 km" }
[[body]]
name = "Earth"
kind = "planet"
mass = "1 Mearth"
radius = "6371 km"
'''


def test_children_may_precede_parents_and_are_placed_correctly():
    w = loads_scenario(MINI).simulation.world
    e, m = w.find("Earth"), w.find("Moonlet")
    d = np.linalg.norm(w.pos[w.index_of(m.id)] - w.pos[w.index_of(e.id)])
    assert d == pytest.approx(7.0e6) and m.parent_id == e.id


def test_barycentric_frame_has_zero_momentum():
    w = load_scenario("scenarios/earth_moon.toml").simulation.world
    p = (w.vel[w.massive] * w.mu[w.massive][:, None]).sum(axis=0)
    assert np.linalg.norm(p) / (w.mu[w.massive].sum() * 1000) < 1e-12


@pytest.mark.parametrize(("bad", "match"), [
    (MINI.replace('parent = "Earth"', 'parent = "Mars"'), "body 'Moonlet': unknown parent 'Mars'"),
    (MINI.replace('kind = "planet"', 'kind = "planet"\nparent = "Moonlet"\norbit = {a = "1 AU"}'),
     "cycle"),
    (MINI.replace('kind = "satellite"', 'kind = "comet"'), "body 'Moonlet': unknown kind 'comet'"),
    (MINI.replace('mass = 1\n', ''), "body 'Moonlet': missing 'mass'"),
    (MINI.replace('orbit = { a = "7000 km" }', 'orbit = { a = "7000 parsec" }'), "body 'Moonlet'"),
    (MINI.replace('radius = "6371 km"', 'radious = "6371 km"'), "body 'Earth': unknown key 'radious'"),
])
def test_errors_name_the_body(bad, match):
    with pytest.raises(ScenarioError, match=match):
        loads_scenario(bad)


def test_round_trip_preserves_state():
    sc = load_scenario("scenarios/earth_moon.toml")
    sc.simulation.advance(0.1)
    again = loads_scenario(dumps_scenario(sc))
    np.testing.assert_allclose(
        again.simulation.world.pos, sc.simulation.world.pos, rtol=1e-12, atol=1e-6
    )
    assert again.simulation.world.time == sc.simulation.world.time


def test_lunar_orbiter_primary_is_moon():
    w = load_scenario("scenarios/earth_moon.toml").simulation.world
    assert find_primary(w, w.find("Lunar Orbiter").id) == w.find("Moon").id


@pytest.mark.parametrize("path", sorted(pathlib.Path("scenarios").glob("*.toml")))
def test_every_bundled_scenario_runs(path):
    sim = load_scenario(path).simulation
    sim.time_warp = 1e5
    for _ in range(50):
        sim.advance(0.016)
    assert np.isfinite(sim.world.pos).all()


def test_zero_max_dt_is_a_scenario_error():  # review I5
    with pytest.raises(ScenarioError, match="max_dt"):
        loads_scenario('max_dt = "0 s"\n' + MINI)


def test_binary_file_is_a_scenario_error(tmp_path):
    p = tmp_path / "bin.png"
    p.write_bytes(b"\x89PNG\r\n\x1a\n\xff\xfe\x00\x80")
    with pytest.raises(ScenarioError):
        load_scenario(p)


@pytest.mark.parametrize(
    "text",
    [
        'name = "x"\nbody = 5\n',
        'name = "x"\nbody = [1]\n',
        'name = "x"\n[[body]]\nname = ["a"]\n',
        'name = "x"\n[[body]]\nname = "A"\nkind = "star"\nmass = 1\nradius = 1\ncolor = 5\n',
        'name = "x"\n[[body]]\nname = "A"\nkind = "star"\nmass = 1\nradius = 1\norbit = 5\n',
        'name = ["x"]\n',
    ],
)
def test_wrong_shapes_are_scenario_errors(text):
    with pytest.raises(ScenarioError):
        loads_scenario(text)


def test_scenario_round_trips_epoch_frame_and_emits_light():
    text = '''name = "x"
epoch = "2000-01-01T12:00:00Z"
frame = "ecliptic"
[[body]]
name = "Lamp"
kind = "planet"
mass = "1 kg"
radius = "1 m"
emits_light = true
state = { pos = [0,0,0], vel = [0,0,0] }
'''
    sc = loads_scenario(text)
    again = loads_scenario(dumps_scenario(sc))
    assert again.epoch == datetime(2000, 1, 1, 12, tzinfo=UTC)
    assert again.frame == "ecliptic"
    assert again.simulation.world.find("Lamp").emits_light is True


def test_scenario_rejects_bad_epoch_and_frame():
    for bad in ('epoch = "yesterday"', 'frame = "galactic"', "epoch = 5",
                'epoch = "2000-01-01T12:00:00"', "frame = 3"):
        with pytest.raises(ScenarioError):
            loads_scenario(f'name = "x"\n{bad}\n')


def test_old_scenarios_default_to_no_epoch_equatorial():
    sc = load_scenario(SCENARIO_DIR / "earth_moon.toml")
    assert sc.epoch is None and sc.frame == "equatorial"


def test_start_paused_round_trips_and_rejects_non_booleans():
    sc = loads_scenario('name = "x"\nstart_paused = true\n')
    assert sc.start_paused and sc.simulation.paused
    assert loads_scenario(dumps_scenario(sc)).start_paused
    assert not loads_scenario('name = "x"\n').simulation.paused
    with pytest.raises(ScenarioError, match="start_paused"):
        loads_scenario('name = "x"\nstart_paused = "yes"\n')


_CRAFT = """
name = "T"
{head}
[[body]]
name = "Earth"
kind = "planet"
mass = "5.972e24 kg"
radius = "6371 km"

[[body]]
name = "Craft"
kind = "{kind}"
mass = "1000 kg"
radius = "2 m"
parent = "Earth"
orbit = {{ a = "7000 km", e = 0 }}
{engine}
{nodes}
"""
_ENGINE = 'engine = { isp = "320 s", propellant = "500 kg" }'
_NODE = """[[body.maneuver]]
time = "2 h"
prograde = "100 m/s"
"""


def _craft(head="", kind="satellite", engine=_ENGINE, nodes=_NODE):
    return _CRAFT.format(head=head, kind=kind, engine=engine, nodes=nodes)


def _scn(text):
    from spacesim.core.scenario import Scenario  # noqa: F401
    return loads_scenario(text)


def test_engine_and_maneuvers_round_trip():
    sc = _scn(_craft())
    b = sc.simulation.world.find("Craft")
    assert b.engine.isp == 320.0 and b.engine.propellant == 500.0
    assert [(m.time, m.prograde, m.normal, m.radial) for m in b.maneuvers] == [(7200.0, 100.0, 0.0, 0.0)]
    b2 = loads_scenario(dumps_scenario(sc)).simulation.world.find("Craft")
    assert (b2.engine.isp, b2.engine.propellant) == (320.0, 500.0)
    assert b2.maneuvers == b.maneuvers


def test_maneuver_time_as_date_needs_epoch():
    node = '[[body.maneuver]]\ntime = "2000-01-01T01:00:00Z"\nprograde = 1\n'
    sc = _scn(_craft(head='epoch = "2000-01-01T00:00:00Z"', nodes=node))
    assert sc.simulation.world.find("Craft").maneuvers[0].time == 3600.0
    with pytest.raises(ScenarioError, match="epoch"):
        _scn(_craft(nodes=node))


def test_past_nodes_dropped_with_notice():
    node = '[[body.maneuver]]\ntime = "1 h"\nprograde = 1\n'
    sc = _scn(_craft(head="time = 7200", nodes=node))
    assert sc.simulation.world.find("Craft").maneuvers == []
    assert any("already in the past" in e.text for e in sc.simulation.events)
    assert len(sc.simulation.events) == 1


def test_engine_on_planet_is_scenario_error():
    with pytest.raises(ScenarioError, match="Craft"):
        _scn(_craft(kind="planet", nodes=""))


def test_maneuver_without_engine_is_scenario_error():
    with pytest.raises(ScenarioError, match="Craft.*engine"):
        _scn(_craft(engine=""))


def test_bad_isp_is_scenario_error():
    with pytest.raises(ScenarioError, match="Craft"):
        _scn(_craft(engine='engine = { isp = "fast", propellant = "500 kg" }'))


def test_unknown_engine_key_is_scenario_error():
    with pytest.raises(ScenarioError, match="Craft"):
        _scn(_craft(engine='engine = { isp = "320 s", propellant = "500 kg", thrust = 1 }'))


def test_pause_before_burn_round_trip():
    sc = _scn(_craft(head="pause_before_burn = true"))
    assert sc.simulation.pause_before_burn is True
    text = dumps_scenario(sc)
    assert loads_scenario(text).simulation.pause_before_burn is True
    off = dumps_scenario(_scn(_craft()))
    assert "pause_before_burn" not in off
    assert loads_scenario(off).simulation.pause_before_burn is False


def test_bundled_leo_to_geo_reaches_geo():
    from spacesim.core.kepler import state_to_elements

    sim = load_scenario(SCENARIO_DIR / "leo_to_geo.toml").simulation
    world = sim.world
    stage = world.find("Transfer Stage")
    t_end = stage.maneuvers[1].time + 60.0
    sim.run_until(t_end, 200_000)
    assert world.time == t_end
    assert stage.maneuvers == []
    earth = world.find("Earth")
    si, ei = world.index_of(stage.id), world.index_of(earth.id)
    mu = 6.67430e-11 * (stage.mass + earth.mass)
    el = state_to_elements(mu, world.pos[si] - world.pos[ei], world.vel[si] - world.vel[ei])
    assert el.a == pytest.approx(42164e3, rel=0.01)
    assert el.e < 0.02


def test_huge_delta_v_in_a_scenario_is_a_readable_error():
    node = '[[body.maneuver]]\ntime = 7200\nprograde = "1e200 m/s"\n'
    with pytest.raises(ScenarioError, match="10,000 km/s"):
        _scn(_craft(nodes=node))



def _planet_doc(extra="", head=""):
    # top-level keys must precede the [[body]] table
    return f'{head}\nname = "t"\n[[body]]\nname = "P"\nkind = "planet"\nmass = "1 Mearth"\nradius = "6371 km"\n{extra}\n'


def test_physics_keys_round_trip():
    sc = loads_scenario(_planet_doc('j2 = 1.0e-3\natmosphere = true\ndrag = 0.01\npole = [0, 1, 0]'))
    b = sc.simulation.world.find("P")
    assert (b.j2, b.atmosphere, b.drag) == (1.0e-3, True, 0.01)
    assert b.pole == pytest.approx((0.0, 1.0, 0.0))
    b2 = loads_scenario(dumps_scenario(sc)).simulation.world.find("P")
    assert (b2.j2, b2.atmosphere, b2.drag) == (1.0e-3, True, 0.01)
    assert b2.pole == pytest.approx((0.0, 1.0, 0.0))


@pytest.mark.parametrize("frame", ["equatorial", "ecliptic"])
def test_pole_defaults_by_frame(frame):
    from spacesim.core.tle import OBLIQUITY_J2000 as eps
    b = loads_scenario(_planet_doc(head=f'frame = "{frame}"')).simulation.world.find("P")
    want = (0.0, 0.0, 1.0) if frame == "equatorial" else (0.0, np.sin(eps), np.cos(eps))
    assert b.pole == pytest.approx(want, abs=1e-6)
    # a default pole is not written back
    text = dumps_scenario(loads_scenario(_planet_doc(head=f'frame = "{frame}"')))
    assert "pole" not in text


@pytest.mark.parametrize(("extra", "match"), [
    ('drag = nan', "drag"),
    ('drag = "0.01 m"', "drag"),
    ('j2 = -1.0e-3', "j2"),
    ('pole = [0, 0, 0]', "pole"),
    ('atmosphere = "yes"', "atmosphere"),
])
def test_bad_physics_values_are_scenario_errors(extra, match):
    with pytest.raises(ScenarioError, match=match):
        loads_scenario(_planet_doc(extra))


def test_old_file_saves_without_new_keys():
    text = dumps_scenario(loads_scenario(MINI))
    for key in ("j2", "pole", "atmosphere", "drag", "perturbations"):
        assert key not in text


def test_perturbations_flag_round_trip():
    off = loads_scenario(_planet_doc(head="perturbations = false"))
    assert off.simulation.perturbations is False
    assert "perturbations = false" in dumps_scenario(off)
    assert loads_scenario(dumps_scenario(off)).simulation.perturbations is False
    assert loads_scenario(_planet_doc()).simulation.perturbations is True
    with pytest.raises(ScenarioError, match="perturbations"):
        loads_scenario(_planet_doc(head='perturbations = "no"'))


@pytest.mark.parametrize("name", ["earth_moon", "solar_system", "leo_to_geo"])
def test_bundled_earth_has_j2_and_atmosphere(name):
    earth = load_scenario(SCENARIO_DIR / f"{name}.toml").simulation.world.find("Earth")
    assert earth.j2 == pytest.approx(1.08263e-3)
    assert earth.atmosphere is True


_SUN_BELT = """
name = "x"
[[body]]
name = "Sun"
kind = "star"
mass = "1.989e30 kg"
radius = "6.957e8 m"
[[body]]
name = "Jup"
kind = "planet"
mass = 1.9e27
radius = 7e7
parent = "Sun"
orbit = { a = "5.2 AU" }
{extra}
"""


def _sun_text(extra: str = "") -> str:
    return _SUN_BELT.replace("{extra}", extra)


def test_rings_round_trip():
    text = _sun_text().replace(
        'orbit = { a = "5.2 AU" }',
        'orbit = { a = "5.2 AU" }\nrings = { inner = "9e7 m", outer = "1.4e8 m", color = [0.5, 0.6, 0.7], opacity = 0.5 }',
    )
    sc = loads_scenario(text)
    rings = sc.simulation.world.find("Jup").rings
    assert (rings.inner, rings.outer, rings.color, rings.opacity) == (9e7, 1.4e8, (0.5, 0.6, 0.7), 0.5)
    again = loads_scenario(dumps_scenario(sc)).simulation.world.find("Jup").rings
    assert again == rings


def test_rings_inner_below_radius_rejected():
    text = _sun_text().replace(
        'orbit = { a = "5.2 AU" }', 'orbit = { a = "5.2 AU" }\nrings = { inner = "1e7 m", outer = "1.4e8 m" }'
    )
    with pytest.raises(ScenarioError, match="Jup.*inside"):
        loads_scenario(text)


def test_comet_flag_round_trip_and_kind_check():
    text = _sun_text().replace("{x}", "") + """
[[body]]
name = "Halley"
kind = "asteroid"
mass = 2e14
radius = 5000
parent = "Sun"
orbit = { a = "17 AU", e = 0.9 }
comet = true
"""
    sc = loads_scenario(text)
    assert sc.simulation.world.find("Halley").comet
    assert loads_scenario(dumps_scenario(sc)).simulation.world.find("Halley").comet
    with pytest.raises(ScenarioError, match="Jup.*comet"):
        loads_scenario(_sun_text("comet = true"))


def test_belt_round_trip_single_and_pair_parent():
    text = _sun_text() + """
[[belt]]
name = "Main"
parent = "Sun"
inner = "2.2 AU"
outer = "3.2 AU"
count = 500
max_e = 0.2
tilt = 5
spread = 3
color = [0.1, 0.2, 0.3]
seed = 7
[[belt]]
name = "Circum"
parent = ["Sun", "Jup"]
inner = "10 AU"
outer = "12 AU"
count = 100
"""
    sc = loads_scenario(text)
    w = sc.simulation.world
    main, circum = w.belts
    assert main.parent == w.find("Sun").id and math.isclose(main.tilt, math.radians(5))
    assert circum.parent == (w.find("Sun").id, w.find("Jup").id)
    again = loads_scenario(dumps_scenario(sc)).simulation.world
    for a, b in zip(w.belts, again.belts, strict=True):
        assert (a.name, a.parent, a.count, a.seed, a.color) == (b.name, b.parent, b.count, b.seed, b.color)
        assert a.inner == b.inner and a.outer == b.outer
        assert math.isclose(a.tilt, b.tilt) and math.isclose(a.spread, b.spread) and a.max_e == b.max_e


def test_belt_unknown_parent_is_scenario_error():
    text = _sun_text() + '[[belt]]\nname = "B"\nparent = "Nope"\ninner = "1 AU"\nouter = "2 AU"\ncount = 10\n'
    with pytest.raises(ScenarioError, match="belt 'B'.*Nope"):
        loads_scenario(text)


def test_belts_over_total_cap_is_scenario_error():
    one = '[[belt]]\nname = "B{n}"\nparent = "Sun"\ninner = "1 AU"\nouter = "2 AU"\ncount = 20000\n'
    text = _sun_text() + "".join(one.replace("{n}", str(n)) for n in range(3))
    with pytest.raises(ScenarioError, match=r"belts total 60,000 rocks; the limit is 50,000"):
        loads_scenario(text)


def test_bad_belt_values_are_scenario_errors():
    text = _sun_text() + '[[belt]]\nname = "B"\nparent = "Sun"\ninner = "2 AU"\nouter = "1 AU"\ncount = 10\n'
    with pytest.raises(ScenarioError, match="belt 'B'"):
        loads_scenario(text)


def test_old_file_saves_without_rings_comet_belt_keys():
    out = dumps_scenario(load_scenario("scenarios/earth_moon.toml"))
    for key in ("rings", "comet", "belt"):
        assert key not in out


def test_rings_opacity_bounds():
    from spacesim.core.bodies import Rings

    assert Rings(inner=1e7, outer=2e7, opacity=0.0).opacity == 0.0
    assert Rings(inner=1e7, outer=2e7, opacity=1.0).opacity == 1.0
    for bad in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="opacity"):
            Rings(inner=1e7, outer=2e7, opacity=bad)


def test_bundled_saturn_loads_with_rings():
    from spacesim.core.hierarchy import osculating_elements

    w = load_scenario(SCENARIO_DIR / "saturn.toml").simulation.world
    saturn = w.find("Saturn")
    assert saturn.rings is not None
    assert (saturn.rings.inner, saturn.rings.outer) == pytest.approx((74.5e6, 136.78e6))
    assert saturn.pole == pytest.approx((0.08548, 0.07324, 0.99364), abs=1e-4)
    ring_normal = np.array(saturn.pole)
    for name in ("Mimas", "Enceladus", "Tethys", "Dione", "Rhea", "Titan"):
        moon = w.find(name)
        assert find_primary(w, moon.id) == saturn.id
        rel = w.pos[w.index_of(moon.id)] - w.pos[w.index_of(saturn.id)]
        vel = w.vel[w.index_of(moon.id)] - w.vel[w.index_of(saturn.id)]
        h = np.cross(rel, vel)
        # orbit lies in the ring plane: angular momentum is along the pole
        assert abs(h @ ring_normal) / np.linalg.norm(h) == pytest.approx(1.0, abs=1e-6)
        assert osculating_elements(w, moon.id)[1].e == pytest.approx(0.0, abs=1e-6)


def test_bundled_binary_star_circumbinary_reference():
    from spacesim.core.hierarchy import orbit_reference, tight_binaries

    sc = load_scenario(SCENARIO_DIR / "binary_star.toml")
    assert sc.start_paused
    w = sc.simulation.world
    a, b, planet = w.find("Star A"), w.find("Star B"), w.find("Tatooine")
    assert (a.mass, b.mass) == pytest.approx((1.98847e30, 0.8 * 1.98847e30))
    assert b.parent_id == a.id
    assert find_primary(w, b.id) == a.id
    assert find_primary(w, a.id) is None
    assert tight_binaries(w) == [(a.id, b.id)] or tight_binaries(w) == [(b.id, a.id)]
    centre, _vel, mu, primary = orbit_reference(w, planet.id)
    assert primary == a.id
    ia, ib = w.index_of(a.id), w.index_of(b.id)
    barycentre = (a.mass * w.pos[ia] + b.mass * w.pos[ib]) / (a.mass + b.mass)
    np.testing.assert_allclose(centre, barycentre)
    assert mu == pytest.approx(6.6743e-11 * (a.mass + b.mass + planet.mass))
    # the planet is bound and near-circular about the barycentre, not about Star A alone
    rel = w.pos[w.index_of(planet.id)] - centre
    v2 = float(np.sum((w.vel[w.index_of(planet.id)] - _vel) ** 2))
    energy = v2 / 2 - mu / float(np.linalg.norm(rel))
    assert -mu / (2 * energy) == pytest.approx(1.5 * 1.495978707e11, rel=0.01)
    (belt,) = w.belts
    assert belt.parent_ids == (a.id, b.id)
    assert belt.count == 8000


def test_solar_system_has_belt_and_halley():
    w = load_scenario(SCENARIO_DIR / "solar_system.toml").simulation.world
    (belt,) = w.belts
    assert belt.name == "Main belt"
    assert belt.parent_ids == (w.find("Sun").id,)
    assert belt.count == 12000
    assert belt.max_e == pytest.approx(0.15)
    assert math.degrees(belt.spread) == pytest.approx(6.0)
    halley = w.find("Halley's Comet")
    assert halley.comet
    assert halley.kind.value == "asteroid"
    sun = w.find("Sun")
    assert halley.parent_id == sun.id
    # placed near perihelion (for show) so its tail is visible as soon as the scenario loads
    r = np.linalg.norm(w.pos[w.index_of(halley.id)] - w.pos[w.index_of(sun.id)])
    assert r < 2 * AU


def test_all_bundled_scenarios_under_rock_cap():
    from spacesim.core.belts import MAX_TOTAL_ROCKS

    paths = sorted(SCENARIO_DIR.glob("*.toml"))
    assert len(paths) >= 6
    for path in paths:
        w = load_scenario(path).simulation.world
        assert sum(b.count for b in w.belts) <= MAX_TOTAL_ROCKS, path.name
