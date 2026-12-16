import math

import pytest

from spacesim.core.hierarchy import find_primary, osculating_elements, soi_radius


def ids(w):
    return {b.name: b.id for b in w.bodies}


def test_earth_soi(sun_earth_moon_iss):
    w = sun_earth_moon_iss
    assert soi_radius(w, ids(w)["Earth"]) == pytest.approx(9.24e8, rel=0.02)
    assert soi_radius(w, ids(w)["Sun"]) == math.inf


def test_primaries(sun_earth_moon_iss):
    w = sun_earth_moon_iss
    n = ids(w)
    assert find_primary(w, n["Moon"]) == n["Earth"]  # even though the Sun pulls harder
    assert find_primary(w, n["ISS"]) == n["Earth"]
    assert find_primary(w, n["Earth"]) == n["Sun"]
    assert find_primary(w, n["Sun"]) is None


def test_osculating_elements_of_iss(sun_earth_moon_iss):
    w = sun_earth_moon_iss
    primary, el = osculating_elements(w, ids(w)["ISS"])
    assert primary == ids(w)["Earth"]
    assert el.a == pytest.approx(6.778e6, rel=1e-6) and el.e < 1e-6


def test_flyby_primaries_before_encounter():  # review C1
    from spacesim.core.scenario import load_scenario

    w = load_scenario("scenarios/black_hole_flyby.toml").simulation.world
    n = ids(w)
    for planet in ("Cinder", "Ash", "Slate"):
        assert find_primary(w, n[planet]) == n["Ember"]
    assert find_primary(w, n["Ember"]) is None
    assert find_primary(w, n["Abyss"]) is None


def test_parentless_heavy_body_listed_first_does_not_steal_primary():  # review C1
    from spacesim.core.bodies import Body
    from spacesim.core.units import AU, M_EARTH, M_SUN
    from spacesim.core.world import World

    w = World()
    w.add(Body("BH", "black_hole", 10 * M_SUN), [1e13, 0, 0], [0, 0, 0])
    sun = w.add(Body("Sun", "star", M_SUN, 7e8), [0, 0, 0], [0, 0, 0])
    earth = w.add(Body("Earth", "planet", M_EARTH, 6.4e6, parent_id=sun), [AU, 0, 0], [0, 0, 0])
    assert find_primary(w, earth) == sun
