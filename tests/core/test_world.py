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


def test_world_copy_is_independent():
    from spacesim.core.propulsion import Engine, Maneuver

    w = World()
    w.add(Body("Earth", "planet", M_EARTH, 6.4e6), [0, 0, 0], [0, 0, 0])
    craft = Body("Craft", "satellite", 1000.0, 2.0, engine=Engine(320.0, 500.0),
                 maneuvers=[Maneuver(10.0, prograde=1.0)])
    cid = w.add(craft, [7e6, 0, 0], [0, 7500.0, 0])
    w.time = 123.0
    c = w.copy()
    assert c.time == 123.0 and [b.id for b in c.bodies] == [b.id for b in w.bodies]
    assert c._next_id == w._next_id
    c.pos[c.index_of(cid)] += 1.0
    cb = c.get(cid)
    cb.engine.propellant = 1.0
    cb.maneuvers.append(Maneuver(20.0))
    assert w.pos[w.index_of(cid)].tolist() == [7e6, 0, 0]
    assert w.get(cid).engine.propellant == 500.0
    assert len(w.get(cid).maneuvers) == 1
    assert cb is not w.get(cid)


def test_world_copy_drop_reparents_children():
    w = World()
    p = w.add(Body("Planet", "planet", M_EARTH, 1.0), [0, 0, 0], [0, 0, 0])
    m = w.add(Body("Moon", "moon", 7e22, 1.0, parent_id=p), [1e8, 0, 0], [0, 0, 0])
    s = w.add(Body("Probe", "satellite", 1.0, 1.0, parent_id=m), [1.01e8, 0, 0], [0, 0, 0])
    c = w.copy(drop=[m])
    assert [b.id for b in c.bodies] == [p, s]
    assert c.get(s).parent_id == p
    assert c.pos.shape == (2, 3) and c.index_of(s) == 1
    assert w.get(s).parent_id == m and len(w) == 3
    c2 = w.copy(drop=[m, p])
    assert c2.get(s).parent_id is None


def test_edits_counts_invalidations_not_stepping():
    from spacesim.core.simulation import Simulation

    w = World()
    w.add(Body("A", "planet", M_EARTH, 1.0), [0, 0, 0], [0, 0, 0])
    w.add(Body("B", "satellite", 100.0, 1.0), [1.0e7, 0, 0], [0, 7000.0, 0])
    assert w.edits >= 1
    before = w.edits
    w.invalidate()
    assert w.edits == before + 1
    sim = Simulation(w)
    sim.advance(5.0)
    sim.run_until(w.time + 50.0, 10**6)
    assert w.edits == before + 1


def test_add_many_matches_repeated_add():
    from spacesim.core.bodies import Body
    from spacesim.core.world import World

    one, many = World(), World()
    specs = [(Body(f"b{i}", "satellite", 1.0, 1.0), [i, 0, 0], [0, i, 0]) for i in range(3)]
    for b, p, v in specs:
        one.add(Body(b.name, "satellite", 1.0, 1.0), p, v)
    ids = many.add_many([b for b, _, _ in specs], [p for _, p, _ in specs], [v for _, _, v in specs])
    assert ids == [b.id for b in one.bodies]
    assert (many.pos == one.pos).all() and (many.vel == one.vel).all()
    assert many.index_of(ids[2]) == 2 and many.add(Body("x", "satellite", 1.0, 1.0), [0, 0, 0], [0, 0, 0]) == 3
    assert many.add_many([], [], []) == []
