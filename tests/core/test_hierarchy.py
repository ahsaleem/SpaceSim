import math

import numpy as np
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


# -- circumbinary reference ---------------------------------------------------------------------


def _binary_world(planet_r: float, planet_mass: float = 6e24, planet_kind: str = "planet"):
    """Stars of 1.0 and 0.8 Msun on a 0.2 AU circular orbit, plus a planet on a circular orbit
    about their barycentre (placed at the origin) at planet_r."""
    from spacesim.core.bodies import Body
    from spacesim.core.units import AU, M_SUN, G
    from spacesim.core.world import World

    m_a, m_b, d = 1.0 * M_SUN, 0.8 * M_SUN, 0.2 * AU
    total = m_a + m_b
    v_rel = math.sqrt(G * total / d)
    w = World()
    a = w.add(Body("A", "star", m_a, 7e8), [-d * m_b / total, 0, 0], [0, -v_rel * m_b / total, 0])
    b = w.add(
        Body("B", "star", m_b, 6e8, parent_id=a),
        [d * m_a / total, 0, 0],
        [0, v_rel * m_a / total, 0],
    )
    v_p = math.sqrt(G * (total + planet_mass) / planet_r)
    p = w.add(Body("P", planet_kind, planet_mass, 6e6, parent_id=a), [0, planet_r, 0], [-v_p, 0, 0])
    return w, a, b, p, d


def test_single_star_reference_unchanged(sun_earth_moon_iss):
    from spacesim.core.hierarchy import orbit_reference
    from spacesim.core.kepler import state_to_elements
    from spacesim.core.scenario import load_scenario
    from spacesim.core.units import G

    worlds = [
        sun_earth_moon_iss,
        load_scenario("scenarios/earth_moon.toml").simulation.world,
        load_scenario("scenarios/solar_system.toml").simulation.world,
    ]
    for w in worlds:
        for body in w.bodies:
            primary = find_primary(w, body.id)
            got = osculating_elements(w, body.id)
            if primary is None:
                assert got is None and orbit_reference(w, body.id) is None
                continue
            i, j = w.index_of(body.id), w.index_of(primary)
            expected = state_to_elements(
                G * (body.mass + w.bodies[j].mass), w.pos[i] - w.pos[j], w.vel[i] - w.vel[j]
            )
            assert got == (primary, expected)  # bit-identical, not approx
            centre_pos, centre_vel, mu, pid = orbit_reference(w, body.id)
            assert pid == primary and mu == G * (body.mass + w.bodies[j].mass)
            assert (centre_pos == w.pos[j]).all() and (centre_vel == w.vel[j]).all()


def test_circumbinary_planet_uses_pair_barycentre():
    from spacesim.core.hierarchy import orbit_reference
    from spacesim.core.units import M_SUN, G

    w, a, _b, p, d = _binary_world(planet_r=6 * 0.2 * 1.495978707e11)
    centre_pos, centre_vel, mu, primary = orbit_reference(w, p)
    assert primary == a == find_primary(w, p)
    assert np.allclose(centre_pos, 0.0, atol=1.0) and np.allclose(centre_vel, 0.0, atol=1e-6)
    assert mu == pytest.approx(G * (1.8 * M_SUN + 6e24), rel=1e-12)
    primary_id, el = osculating_elements(w, p)
    assert primary_id == a and el.e < 1e-6
    assert el.a == pytest.approx(6 * d, rel=1e-6)


def test_s_type_planet_keeps_its_star():
    from spacesim.core.bodies import Body
    from spacesim.core.hierarchy import orbit_reference
    from spacesim.core.kepler import OrbitalElements, elements_to_state
    from spacesim.core.units import G

    # find_primary lets B's SOI (about A) claim the space near A, so a planet 0.1d from A reports
    # B as primary; either way the reference is that single star, never the barycentre.
    for star_name in ("A", "B"):
        w, a, b, _p, d = _binary_world(planet_r=6 * 0.2 * 1.495978707e11)
        star = a if star_name == "A" else b
        row = w.index_of(star)
        mass = w.get(star).mass
        r, v = elements_to_state(G * (mass + 6e24), OrbitalElements.from_a(0.1 * d, 0.0))
        s = w.add(Body("S", "planet", 6e24, 6e6, parent_id=star), w.pos[row] + r, w.vel[row] + v)
        primary = find_primary(w, s)
        assert primary in (a, b)
        centre_pos, centre_vel, mu, pid = orbit_reference(w, s)
        j = w.index_of(primary)
        assert pid == primary
        assert (centre_pos == w.pos[j]).all() and (centre_vel == w.vel[j]).all()
        assert mu == G * (w.get(primary).mass + 6e24)


def test_reference_stable_over_binary_period():
    from spacesim.core.hierarchy import orbit_reference
    from spacesim.core.simulation import Simulation
    from spacesim.core.units import AU, M_SUN, G

    w, a, _b, p, d = _binary_world(planet_r=1.5 * AU)
    period = 2 * math.pi * math.sqrt(d**3 / (G * 1.8 * M_SUN))
    sim = Simulation(w, max_dt=period / 2000)
    seen = set()
    for _ in range(50):
        sim.step(period / 50)
        ref = orbit_reference(w, p)
        uses_barycentre = not np.array_equal(ref[0], w.pos[w.index_of(ref[3])])
        seen.add((ref[3], uses_barycentre))
    assert seen == {(a, True)}


def test_barycentric_orbit_line_stays_closed():
    from spacesim.core.simulation import Simulation
    from spacesim.core.units import AU, M_SUN, G

    w, _a, _b, p, d = _binary_world(planet_r=1.5 * AU)
    period = 2 * math.pi * math.sqrt(d**3 / (G * 1.8 * M_SUN))
    Simulation(w, max_dt=period / 2000).step(period / 3)
    el = osculating_elements(w, p)[1]
    assert el.e < 0.01 and el.a == pytest.approx(1.5 * AU, rel=0.01)


def test_tight_binaries(sun_earth_moon_iss):
    from spacesim.core.bodies import Body
    from spacesim.core.hierarchy import tight_binaries

    assert tight_binaries(sun_earth_moon_iss) == []  # Sun/Earth and Earth/Moon are not comparable
    w, a, b, _p, _d = _binary_world(planet_r=1.5 * 1.495978707e11)
    assert tight_binaries(w) == [(a, b)]
    # A planet with a big moon (Pluto-Charon) counts too; the heavier body comes first.
    w3 = type(w)()
    big = w3.add(Body("Pluto", "planet", 1.3e22, 1.2e6), [0, 0, 0], [0, 0, 0])
    w3.add(Body("Charon", "moon", 1.6e21, 6e5, parent_id=big), [1.9e7, 0, 0], [0, 200.0, 0])
    assert tight_binaries(w3) == [(big, big + 1)]


def test_circumbinary_pair_names_primary_and_companion(sun_earth_moon_iss):
    from spacesim.core.hierarchy import circumbinary_pair

    w, a, b, p, _d = _binary_world(planet_r=6 * 0.2 * 1.495978707e11)
    assert circumbinary_pair(w, p) == (a, b)
    assert circumbinary_pair(w, b) is None  # a member of the pair orbits its partner
    w2, *_ = _binary_world(planet_r=2 * 0.2 * 1.495978707e11)  # inside 3x the separation
    assert circumbinary_pair(w2, w2.find("P").id) is None
    sem = sun_earth_moon_iss
    assert circumbinary_pair(sem, sem.find("Earth").id) is None
    assert circumbinary_pair(sem, sem.find("Sun").id) is None
