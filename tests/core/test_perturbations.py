import math
import time

import numpy as np
import pytest

from spacesim.core.bodies import EARTH_J2, Body, BodyKind
from spacesim.core.perturbations import (
    DENSITY_TABLE,
    density,
    drag_accelerations,
    drag_timescale,
    j2_accelerations,
    perturbation_accelerations,
)
from spacesim.core.units import G
from spacesim.core.world import World

M_EARTH = 5.972e24
R_EARTH = 6.371e6
MU = G * M_EARTH


def earth_world(*, pole=(0, 0, 1), period=0.0, j2=EARTH_J2, atmosphere=True):
    w = World()
    w.add(
        Body("Earth", BodyKind.PLANET, M_EARTH, R_EARTH, j2=j2, pole=pole, atmosphere=atmosphere,
             rotation_period=period),
        [0, 0, 0], [0, 0, 0],
    )
    return w


def add_sat(w, pos, vel=(0, 0, 0), drag=0.01, kind=BodyKind.SATELLITE, mass=1.0):
    return w.add(Body("s", kind, mass, drag=drag), pos, vel)


def test_density_table_rows():
    assert len(DENSITY_TABLE) == 28
    assert density(0) == 1.225
    assert density(400e3) == pytest.approx(3.725e-12, rel=0.01)
    assert density(2.5e6) == 0
    assert density(-1e3) == 1.225
    rho = density(np.linspace(0, 2.0e6, 4001))
    assert np.all(np.diff(rho) <= 0)


def potential(p, mu, r_eq, j2, k):
    r = np.linalg.norm(p)
    z = p @ k
    return -(mu / r) * j2 * (r_eq / r) ** 2 * (3 * z * z / r**2 - 1) / 2


@pytest.mark.parametrize("p", [(7e6, 0, 0), (0, 0, 7e6), (5e6, 0, 5e6)])
def test_j2_matches_potential_gradient(p):
    w = earth_world()
    add_sat(w, p)
    a = j2_accelerations(w, w.pos)[1]
    k = np.array([0, 0, 1.0])
    p = np.array(p, dtype=float)
    h = 1.0
    grad = np.array([
        (potential(p + h * e, MU, R_EARTH, EARTH_J2, k) - potential(p - h * e, MU, R_EARTH, EARTH_J2, k)) / (2 * h)
        for e in np.eye(3)
    ])
    expected = grad  # U is the potential in the a = +grad(U) convention
    assert np.linalg.norm(a - expected) / np.linalg.norm(expected) < 1e-6


def test_j2_on_equator_points_inward_extra():
    w = earth_world()
    add_sat(w, (7e6, 0, 0))
    a = j2_accelerations(w, w.pos)[1]
    assert a[0] < 0
    assert abs(a[1]) < 1e-15 and abs(a[2]) < 1e-15


def test_j2_ecliptic_pole_rotates_field():
    eps = math.radians(23.44)
    c, s = math.cos(eps), math.sin(eps)
    rot = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    base = earth_world()
    add_sat(base, (5e6, 1e6, 4e6))
    a0 = j2_accelerations(base, base.pos)[1]
    tilted = earth_world(pole=tuple(rot @ [0, 0, 1]))
    add_sat(tilted, tuple(rot @ [5e6, 1e6, 4e6]))
    a1 = j2_accelerations(tilted, tilted.pos)[1]
    assert np.allclose(a1, rot @ a0, rtol=1e-9, atol=1e-18)


def test_j2_skipped_near_centre():
    w = earth_world()
    add_sat(w, (0.1 * R_EARTH, 0, 0))
    add_sat(w, (0, 0, 0))
    a = j2_accelerations(w, w.pos)
    assert np.all(np.isfinite(a))
    assert np.all(a == 0)


def test_j2_reaction_on_oblate_body_for_massive_target():
    w = earth_world()
    moon_mass = 7.3e22
    w.add(Body("Moon", BodyKind.MOON, moon_mass, 1.7e6), [3.8e7, 1e7, 5e6], [0, 0, 0])
    a = j2_accelerations(w, w.pos)
    assert np.any(a[1] != 0)
    total = M_EARTH * a[0] + moon_mass * a[1]
    assert np.linalg.norm(total) < 1e-9 * moon_mass * np.linalg.norm(a[1])


def test_drag_opposes_relative_velocity():
    w = earth_world()
    add_sat(w, (R_EARTH + 400e3, 0, 0), (0, 7000.0, 1000.0), drag=0.02)
    a = drag_accelerations(w, w.pos, w.vel)[1]
    v = w.vel[1]
    speed = np.linalg.norm(v)
    assert np.allclose(a / np.linalg.norm(a), -v / speed)
    assert np.linalg.norm(a) == pytest.approx(0.5 * density(400e3) * 0.02 * speed**2, rel=1e-9)


def test_drag_uses_corotating_air():
    w = earth_world(period=86164.1)
    pos = np.array([R_EARTH + 300e3, 0, 0])
    omega = 2 * math.pi / 86164.1
    add_sat(w, pos, np.cross([0, 0, omega], pos))
    assert np.allclose(drag_accelerations(w, w.pos, w.vel)[1], 0, atol=1e-30)


def test_drag_only_test_particles_inside_ceiling():
    w = earth_world()
    w.add(Body("Moon", BodyKind.MOON, 7.3e22, 1.7e6, drag=1.0), [R_EARTH + 300e3, 0, 0], [0, 7000, 0])
    add_sat(w, (R_EARTH + 2.5e6, 0, 0), (0, 5000, 0))
    a = drag_accelerations(w, w.pos, w.vel)
    assert np.all(a == 0)


def test_no_perturbing_bodies_returns_zeros():
    w = earth_world(j2=0.0, atmosphere=False)
    add_sat(w, (7e6, 0, 0), (0, 7000, 0))
    assert np.all(perturbation_accelerations(w, w.pos, w.vel) == 0)
    assert drag_timescale(w) == math.inf


def test_drag_timescale_finite_when_dragged():
    w = earth_world()
    add_sat(w, (R_EARTH + 300e3, 0, 0), (0, 7700, 0))
    assert 0 < drag_timescale(w) < math.inf


def test_nearest_atmosphere_body_wins():
    w = earth_world()
    w.add(Body("Mars", BodyKind.PLANET, 6.4e23, 3.39e6, atmosphere=True), [1e7, 0, 0], [0, 0, 0])
    sat = add_sat(w, (1e7 + 3.39e6 + 200e3, 0, 0), (0, 3000, 0))
    a = drag_accelerations(w, w.pos, w.vel)[w.index_of(sat)]
    expected = 0.5 * density(200e3) * 0.01 * 3000**2
    assert np.linalg.norm(a) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize(
    "kwargs",
    [{"drag": -1.0}, {"drag": 101.0}, {"drag": float("nan")}, {"drag": float("inf")},
     {"j2": -0.1}, {"j2": 0.1}, {"j2": float("nan")}, {"pole": (0, 0, 0)}],
)
def test_body_rejects_bad_physics_fields(kwargs):
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        Body("x", BodyKind.PLANET, 1.0, 1.0, **kwargs)


def test_pole_normalised_and_copied():
    w = earth_world(pole=(0, 0, 5))
    w.add(Body("s", BodyKind.SATELLITE, 1.0, drag=0.5), [7e6, 0, 0], [0, 0, 0])
    c = w.copy()
    assert c.bodies[0].pole == (0.0, 0.0, 1.0)
    assert c.bodies[0].j2 == EARTH_J2 and c.bodies[0].atmosphere
    assert c.bodies[1].drag == 0.5
    assert w.spin.tolist() == [0.0, 0.0]


def test_perturbations_vectorised_1000_sats():
    w = earth_world(period=86164.1)
    rng = np.random.default_rng(1)
    n = 1000
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    pos = d * (R_EARTH + rng.uniform(300e3, 1000e3, n))[:, None]
    vel = rng.normal(size=(n, 3)) * 7000
    bodies = [Body(f"s{i}", BodyKind.SATELLITE, 1.0, drag=0.01) for i in range(n)]
    w.add_many(bodies, pos, vel)
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        perturbation_accelerations(w, w.pos, w.vel)
        times.append(time.perf_counter() - t0)
    best = min(times)
    assert best < 5e-3


def test_drag_fast_path_skips_per_body_work(monkeypatch):
    from spacesim.core import perturbations

    def boom(_alt):
        raise AssertionError("density called")

    monkeypatch.setattr(perturbations, "density", boom)
    w = earth_world()
    add_sat(w, (R_EARTH + 300e3, 0, 0), (0, 7700, 0), drag=0.0)
    w.add(Body("Moon", BodyKind.MOON, 7.3e22, 1.7e6), [3.8e8, 0, 0], [0, 1000, 0])
    a = drag_accelerations(w, None, None)  # must not touch positions or velocities
    assert a.shape == (3, 3) and np.all(a == 0)
    airless = earth_world(atmosphere=False)
    add_sat(airless, (R_EARTH + 300e3, 0, 0), (0, 7700, 0), drag=0.5)
    assert np.all(drag_accelerations(airless, None, None) == 0)


def test_drag_timescale_reads_cached_drag(monkeypatch):
    from spacesim.core import perturbations
    from spacesim.core.simulation import Simulation

    w = earth_world()
    add_sat(w, (R_EARTH + 300e3, 0, 0), (0, 7700, 0))
    sim = Simulation(w, max_dt=1.0)
    sim.step(1.0)
    expected = drag_timescale(w.copy())
    assert w.drag_cache is not None
    calls = []

    def counted(*args):
        calls.append(1)
        raise AssertionError("drag recomputed")

    monkeypatch.setattr(perturbations, "drag_accelerations", counted)
    monkeypatch.setattr(perturbations, "density", counted)
    assert drag_timescale(w) == pytest.approx(expected, rel=1e-6)
    assert calls == []
    w.invalidate()
    assert w.drag_cache is None


def test_drag_timescale_ignores_bodies_below_burnup():
    w = earth_world()
    add_sat(w, (R_EARTH + 50e3, 0, 0), (0, 7700, 0), drag=1.0)
    assert np.any(drag_accelerations(w, w.pos, w.vel) != 0)
    assert drag_timescale(w) == math.inf


def pad(w, n):
    """Add n far-away test particles, so J2 takes its NumPy (large-world) path."""
    for i in range(n):
        add_sat(w, (1e12, 1e9 * i, 0))
    return w


@pytest.mark.parametrize("extra", [0, 40])
def test_j2_exactly_zero_beyond_range(extra):
    from spacesim.core.perturbations import J2_RANGE

    w = pad(earth_world(), extra)
    add_sat(w, (0.99 * J2_RANGE * R_EARTH, 0, 1e6))
    add_sat(w, (1.01 * J2_RANGE * R_EARTH, 0, 1e6))
    w.add(Body("Moon", BodyKind.MOON, 7.3e22, 1.7e6), [0, 1.2 * J2_RANGE * R_EARTH, 0], [0, 0, 0])
    a = j2_accelerations(w, w.pos)
    n = extra
    assert np.any(a[1 + n] != 0)
    assert np.all(a[2 + n] == 0) and np.all(a[3 + n] == 0)
    assert np.all(a[0] == 0)  # no reaction from the far moon


def test_j2_small_and_large_paths_agree_bit_for_bit():
    from spacesim.core.perturbations import SMALL_WORLD

    def build(extra):
        w = earth_world(pole=(0.1, 0.3, 1.0))
        w.add(Body("Moon", BodyKind.MOON, 7.3e22, 1.7e6), [3e7, 2e7, 9e6], [0, 0, 0])
        w.add(Body("Moonlet", BodyKind.MOON, 1e20, 1e5), [-4e7, 1e7, -2e7], [0, 0, 0])
        add_sat(w, (7e6, 1e6, 2e6))
        add_sat(w, (-1e6, 2e7, -8e6))
        return pad(w, extra)

    small, large = build(0), build(SMALL_WORLD)
    assert len(small) <= SMALL_WORLD < len(large)
    a_small = j2_accelerations(small, small.pos)
    a_large = j2_accelerations(large, large.pos)
    assert np.all(a_small[:5] != 0)
    assert np.array_equal(a_small, a_large[:5])
    assert np.all(a_large[5:] == 0)
