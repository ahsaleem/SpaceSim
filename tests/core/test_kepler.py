import math

import numpy as np
import pytest

from spacesim.core.kepler import (
    OrbitalElements,
    conic_points,
    elements_to_state,
    mean_to_true,
    solve_kepler,
    state_to_elements,
    true_to_mean,
)

MU = 3.986004418e14


def test_circular_equatorial_state():
    r, v = elements_to_state(MU, OrbitalElements.from_a(7e6, 0.0))
    np.testing.assert_allclose(r, [7e6, 0, 0], atol=1e-6)
    np.testing.assert_allclose(v, [0, math.sqrt(MU / 7e6), 0], rtol=1e-12)


@pytest.mark.parametrize(("M", "e"), [(1.0, 0.5), (0.01, 0.99), (3.0, 0.0), (6.2, 0.7)])
def test_solve_kepler(M, e):
    E = solve_kepler(M, e)
    assert E - e * math.sin(E) == pytest.approx(M, abs=1e-12)


def test_mean_true_round_trip():
    assert true_to_mean(mean_to_true(2.0, 0.6), 0.6) == pytest.approx(2.0, abs=1e-12)


def test_generic_round_trip():
    el = OrbitalElements.from_a(1e7, 0.3, i=0.5, raan=1.0, argp=2.0, nu=2.5)
    back = state_to_elements(MU, *elements_to_state(MU, el))
    for f in ("p", "e", "i", "raan", "argp", "nu"):
        assert getattr(back, f) == pytest.approx(getattr(el, f), rel=1e-9, abs=1e-9)


def test_vis_viva():
    el = OrbitalElements.from_a(2e7, 0.4, i=0.3, nu=1.0)
    r, v = elements_to_state(MU, el)
    assert np.dot(v, v) == pytest.approx(MU * (2 / np.linalg.norm(r) - 1 / el.a), rel=1e-12)


def test_circular_equatorial_round_trip_has_no_nan():  # Review Focus 1
    el = OrbitalElements.from_a(7e6, 0.0, nu=1.2)
    back = state_to_elements(MU, *elements_to_state(MU, el))
    assert back.e < 1e-10 and back.i < 1e-10 and back.raan == 0.0 and back.argp == 0.0
    assert back.nu == pytest.approx(1.2, abs=1e-9)


def test_circular_inclined_round_trip():  # Review Focus 1
    el = OrbitalElements.from_a(7e6, 0.0, i=0.9, raan=0.4, nu=0.7)
    back = state_to_elements(MU, *elements_to_state(MU, el))
    assert back.argp == 0.0
    assert back.raan == pytest.approx(0.4, abs=1e-9) and back.nu == pytest.approx(0.7, abs=1e-9)


@pytest.mark.parametrize("factor", [1.0, 1.5])  # parabolic and hyperbolic, Review Focus 2
def test_escape_trajectory_is_finite(factor):
    r = np.array([7e6, 0, 0])
    v = np.array([0, factor * math.sqrt(2 * MU / 7e6), 0])
    el = state_to_elements(MU, r, v)
    assert el.e >= 1 - 1e-9 and el.period(MU) == math.inf and el.apoapsis == math.inf
    pts = conic_points(el, n=64)
    assert pts.shape == (64, 3) and np.isfinite(pts).all()
    assert np.linalg.norm(pts, axis=1).max() <= 20 * el.periapsis * 1.0001


def test_ellipse_conic_points_lie_on_orbit():
    el = OrbitalElements.from_a(1e7, 0.5, i=0.2)
    radii = np.linalg.norm(conic_points(el, 128), axis=1)
    assert radii.min() == pytest.approx(el.periapsis, rel=1e-3)
    assert radii.max() == pytest.approx(el.apoapsis, rel=1e-3)


def test_from_a_rejects_inconsistent():
    with pytest.raises(ValueError):
        OrbitalElements.from_a(-1e7, 0.5)


@pytest.mark.parametrize("v", [[0.0, 0, 0], [1000.0, 0, 0]])
def test_radial_motion_is_finite(v):  # review I4
    el = state_to_elements(MU, [7e6, 0, 0], v)
    assert all(math.isfinite(getattr(el, f)) for f in ("p", "e", "i", "raan", "argp", "nu"))
    assert el.period(MU) == math.inf
    pts = conic_points(el, 16)
    assert pts.shape == (16, 3) and np.isfinite(pts).all()


def test_near_parabolic_conic_points_do_not_raise():  # review minor, Review Focus 2
    el = OrbitalElements(p=1.4e7, e=1 - 5e-13, i=0.0, raan=0.0, argp=0.0, nu=0.0)
    assert np.isfinite(conic_points(el, 16)).all()


def test_closed_conic_passes_through_the_current_position():  # final review I2
    r = np.array([1.496e11, 0.0, 0.0])
    v = np.array([0.0, 29780.0, 100.0])
    mu = 1.327e20
    el = state_to_elements(mu, r + [1e9, 2e9, 0], v)
    pts = conic_points(el, 256)
    start = r + [1e9, 2e9, 0]
    assert np.linalg.norm(pts - start, axis=1).min() < 1.0  # metres, not thousands of km


def test_time_to_periapsis_from_apoapsis_is_half_period():
    from spacesim.core.kepler import time_to_true_anomaly

    el = OrbitalElements(p=8e6 * (1 - 0.04), e=0.2, i=0.0, raan=0.0, argp=0.0, nu=math.pi)
    assert time_to_true_anomaly(el, MU, 0.0) == pytest.approx(el.period(MU) / 2, rel=1e-9)


@pytest.mark.parametrize("nu0", [0.0, 1.0, 3.0, 5.5])
@pytest.mark.parametrize("target", [0.0, 1.0, 3.0, 5.5])
def test_time_to_true_anomaly_is_positive_and_below_period(nu0, target):
    from spacesim.core.kepler import time_to_true_anomaly

    el = OrbitalElements(p=7.5e6, e=0.3, i=0.2, raan=0.1, argp=0.4, nu=nu0)
    t = time_to_true_anomaly(el, MU, target)
    assert 0.0 < t <= el.period(MU)


def test_time_to_true_anomaly_rejects_open_orbit():
    from spacesim.core.kepler import time_to_true_anomaly

    el = OrbitalElements(p=1e7, e=1.5, i=0.0, raan=0.0, argp=0.0, nu=0.1)
    with pytest.raises(ValueError):
        time_to_true_anomaly(el, MU, 0.0)
