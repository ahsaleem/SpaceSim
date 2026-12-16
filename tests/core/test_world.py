import numpy as np
import pytest

from spacesim.core.bodies import Body, BodyKind, schwarzschild_radius
from spacesim.core.units import M_EARTH, M_SUN
from spacesim.core.world import World


def test_ids_are_stable_and_never_reused():
    w = World()
    a = w.add(Body("A", "planet", M_EARTH, 1.0), [0, 0, 0], [0, 0, 0])
    b = w.add(Body("B", "satellite", 100.0, 1.0), [1, 0, 0], [0, 0, 0])
    w.remove(a)
    c = w.add(Body("C", "satellite", 100.0, 1.0), [2, 0, 0], [0, 0, 0])
    assert (a, b, c) == (0, 1, 2)
    assert w.index_of(b) == 0 and w.index_of(c) == 1
    assert w.pos.shape == (2, 3) and w.pos[w.index_of(c)][0] == 2.0
    with pytest.raises(KeyError):
        w.index_of(a)


def test_massive_mask_and_mu():
    w = World()
    w.add(Body("Earth", BodyKind.PLANET, M_EARTH, 6.4e6), [0, 0, 0], [0, 0, 0])
    w.add(Body("ISS", BodyKind.SATELLITE, 4.2e5, 50.0), [7e6, 0, 0], [0, 0, 0])
    assert w.massive.tolist() == [True, False]
    assert w.mu[0] == pytest.approx(3.986e14, rel=1e-3)


def test_black_hole_gets_schwarzschild_radius():
    bh = Body("BH", "black_hole", 10 * M_SUN)
    assert bh.radius == pytest.approx(schwarzschild_radius(10 * M_SUN))
    assert bh.radius == pytest.approx(29_532, rel=1e-3)


def test_remove_parent_reparents_children_to_grandparent():  # Review Focus 5
    w = World()
    p = w.add(Body("Planet", "planet", M_EARTH, 1.0), [0, 0, 0], [0, 0, 0])
    m = w.add(Body("Moon", "moon", 7e22, 1.0, parent_id=p), [1e8, 0, 0], [0, 0, 0])
    s = w.add(Body("Probe", "satellite", 1.0, 1.0, parent_id=m), [1.01e8, 0, 0], [0, 0, 0])
    w.remove(m)
    assert w.get(s).parent_id == p


def test_negative_mass_rejected():
    with pytest.raises(ValueError):
        Body("X", "planet", -1.0, 1.0)


def test_cached_arrays_follow_mutations():  # review I2 (guards the cache)
    w = World()
    a = w.add(Body("A", "planet", 1e24, 1e6), [0, 0, 0], [0, 0, 0])
    mu0 = w.mu[0]
    w.set_mass(a, 2e24)
    assert w.mu[0] == pytest.approx(2 * mu0)
    w.add(Body("B", "satellite", 1.0, 1.0), [1, 0, 0], [0, 0, 0])
    assert w.massive.tolist() == [True, False] and w.radius.tolist() == [1e6, 1.0]


def test_shift_family_moves_descendants_and_keeps_relative_state(sun_earth_moon_iss):
    w = sun_earth_moon_iss
    earth, moon, iss = (w.find(n).id for n in ("Earth", "Moon", "ISS"))
    rel = w.pos[w.index_of(moon)] - w.pos[w.index_of(earth)]
    w.shift_family(earth, np.array([1e9, 0, 0]), np.array([0, 10.0, 0]))
    assert np.allclose(w.pos[w.index_of(moon)] - w.pos[w.index_of(earth)], rel)
    assert sorted(w.descendants(earth)) == sorted([moon, iss])
    assert w.pos[w.index_of(w.find("Sun").id)].tolist() == [0, 0, 0]
