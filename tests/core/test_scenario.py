import pathlib

import numpy as np
import pytest

from spacesim.core.hierarchy import find_primary
from spacesim.core.scenario import ScenarioError, dumps_scenario, load_scenario, loads_scenario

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
