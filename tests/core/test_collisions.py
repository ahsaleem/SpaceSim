import numpy as np
import pytest

from spacesim.core.bodies import Body, schwarzschild_radius
from spacesim.core.collisions import resolve_collisions
from spacesim.core.units import M_EARTH, M_SUN
from spacesim.core.world import World


def test_satellite_impacts_planet():  # Review Focus 3
    w = World()
    e = w.add(Body("Earth", "planet", M_EARTH, 6.4e6), [0, 0, 0], [0, 0, 0])
    s = w.add(Body("Sat", "satellite", 500.0, 2.0), [6.3e6, 0, 0], [0, 7000, 0])
    events = resolve_collisions(w)
    assert [(ev.absorber_id, ev.absorbed_id) for ev in events] == [(e, s)]
    assert len(w) == 1 and w.get(e).mass == M_EARTH
    assert np.isfinite(w.pos).all() and np.isfinite(w.vel).all()


def test_massive_merge_conserves_momentum():
    w = World()
    a = w.add(Body("A", "planet", 3.0e24, 1e6), [0, 0, 0], [1, 0, 0])
    w.add(Body("B", "planet", 1.0e24, 1e6), [1.5e6, 0, 0], [-1, 0, 0])
    p0 = (w.vel * w.mu[:, None]).sum(axis=0)
    resolve_collisions(w)
    assert len(w) == 1 and w.get(a).mass == pytest.approx(4.0e24)
    np.testing.assert_allclose(w.vel[0] * w.mu[0], p0, rtol=1e-12)
    assert w.get(a).radius == pytest.approx((2e18) ** (1 / 3))


def test_black_hole_grows():
    w = World()
    bh = w.add(Body("BH", "black_hole", 5 * M_SUN), [0, 0, 0], [0, 0, 0])
    w.add(Body("Star", "star", M_SUN, 7e8), [1e8, 0, 0], [0, 0, 0])
    resolve_collisions(w)
    assert w.get(bh).radius == pytest.approx(schwarzschild_radius(6 * M_SUN))


def test_two_test_particles_never_collide():
    w = World()
    w.add(Body("S1", "satellite", 1, 10), [0, 0, 0], [0, 0, 0])
    w.add(Body("S2", "satellite", 1, 10), [1, 0, 0], [0, 0, 0])
    assert resolve_collisions(w) == [] and len(w) == 2


def test_children_of_absorbed_parent_follow_the_absorber():  # review I1
    w = World()
    star = w.add(Body("Star", "star", M_SUN, 7e8), [0, 0, 0], [0, 0, 0])
    planet = w.add(Body("P", "planet", M_EARTH, 6.4e6, parent_id=star), [1.5e11, 0, 0], [0, 0, 0])
    bh = w.add(Body("BH", "black_hole", 5 * M_SUN, parent_id=star), [1e8, 0, 0], [0, 0, 0])
    resolve_collisions(w)
    assert w.get(planet).parent_id == bh and w.get(bh).parent_id is None
