import numpy as np
import pytest

from spacesim.core.bodies import Body, Rings, schwarzschild_radius
from spacesim.core.collisions import resolve_collisions
from spacesim.core.scenario import Scenario, dumps_scenario, loads_scenario
from spacesim.core.simulation import Simulation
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


@pytest.mark.parametrize("outer", [2e6, 1.2e6])
def test_merge_keeps_rings_outside_the_grown_absorber(outer):
    w = World()
    a = w.add(Body("A", "planet", 3.0e24, 1e6, rings=Rings(1.1e6, outer)), [0, 0, 0], [0, 0, 0])
    w.add(Body("B", "planet", 1.0e24, 1e6), [1.5e6, 0, 0], [0, 0, 0])
    resolve_collisions(w)
    body = w.get(a)
    assert body.radius == pytest.approx((2e18) ** (1 / 3))  # grew past the old inner edge
    if outer > body.radius:
        assert body.rings.inner == body.radius and body.rings.outer == outer
    else:
        assert body.rings is None  # swallowed whole
    text = dumps_scenario(Scenario("merged", "", Simulation(w)))
    loads_scenario(text)  # still a valid save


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


def _air_world():
    w = World()
    e = w.add(Body("Earth", "planet", M_EARTH, 6.4e6, atmosphere=True), [0, 0, 0], [0, 0, 0])
    return w, e


def test_burnup_ends_test_particles_below_burnup_altitude():
    from spacesim.core.perturbations import BURNUP_ALTITUDE

    w, e = _air_world()
    low = w.add(Body("Low", "satellite", 1.0), [6.4e6 + 0.9 * BURNUP_ALTITUDE, 0, 0], [0, 7000, 0])
    w.add(Body("High", "satellite", 1.0), [-(6.4e6 + 1.1 * BURNUP_ALTITUDE), 0, 0], [0, 7000, 0])
    w.add(Body("Moonlet", "moon", 1e15, 1e3), [0, 6.4e6 + 0.5 * BURNUP_ALTITUDE, 0], [7000, 0, 0])
    assert resolve_collisions(w) == []
    events = resolve_collisions(w, burnup=True)
    assert [(ev.absorber_id, ev.absorbed_id) for ev in events] == [(e, low)]
    assert len(w) == 3


def test_no_burnup_without_atmosphere():
    w = World()
    w.add(Body("Moon", "moon", 7.3e22, 1.7e6), [0, 0, 0], [0, 0, 0])
    w.add(Body("Low", "satellite", 1.0), [1.7e6 + 10e3, 0, 0], [0, 1600, 0])
    assert resolve_collisions(w, burnup=True) == []
