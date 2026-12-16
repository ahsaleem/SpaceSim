import numpy as np

from spacesim.core.bodies import Body
from spacesim.core.integrators import leapfrog
from spacesim.core.kepler import OrbitalElements, elements_to_state
from spacesim.core.units import M_EARTH, G
from spacesim.core.world import World


def two_body(e):
    w = World()
    w.add(Body("Earth", "planet", M_EARTH, 6.4e6), [0, 0, 0], [0, 0, 0])
    el = OrbitalElements.from_a(1e7, e)
    r, v = elements_to_state(G * M_EARTH, el)
    w.add(Body("Sat", "satellite", 1.0, 1.0), r, v)
    return w, el.period(G * M_EARTH)


def specific_energy(w):
    r = np.linalg.norm(w.pos[1] - w.pos[0])
    v = np.linalg.norm(w.vel[1] - w.vel[0])
    return v * v / 2 - G * M_EARTH / r


def test_circular_orbit_closes_after_one_period():
    w, T = two_body(0.0)
    start = w.pos[1].copy()
    n = 2000
    for _ in range(n):
        leapfrog(w, T / n)
    assert np.linalg.norm(w.pos[1] - start) / 1e7 < 1e-3


def test_energy_bounded_over_ten_eccentric_orbits():
    w, T = two_body(0.5)
    e0 = specific_energy(w)
    n = 2000
    for _ in range(10 * n):
        leapfrog(w, T / n)
    assert abs((specific_energy(w) - e0) / e0) < 1e-4
