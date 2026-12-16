import math

import numpy as np
import pytest

from spacesim.core.bodies import Body, BodyKind
from spacesim.core.propulsion import G0, Engine, Maneuver, burn_frame, delta_v_remaining, mass_after


def test_delta_v_remaining_matches_rocket_equation():
    assert delta_v_remaining(1000.0, Engine(320.0, 500.0)) == pytest.approx(320 * G0 * math.log(2), rel=1e-12)


def test_delta_v_asymmetric_case_distinguishes_formulas():
    assert delta_v_remaining(1000.0, Engine(320.0, 200.0)) == pytest.approx(320 * G0 * math.log(1000 / 800), rel=1e-12)


def test_mass_after_matches_formula():
    assert mass_after(1000.0, 300.0, 100.0) == pytest.approx(1000 * math.exp(-100 / (300 * G0)), rel=1e-12)


def test_delta_v_zero_without_engine_or_propellant():
    assert delta_v_remaining(1000.0, None) == 0.0
    assert delta_v_remaining(1000.0, Engine(320.0, 0.0)) == 0.0


def test_mass_after_inverts_delta_v():
    assert mass_after(1000.0, 320.0, delta_v_remaining(1000.0, Engine(320.0, 500.0))) == pytest.approx(500.0)


@pytest.mark.parametrize("isp, prop", [(0, 1), (-1, 1), (float("nan"), 1), (300, -1), (300, float("inf"))])
def test_engine_rejects_bad_values(isp, prop):
    with pytest.raises(ValueError):
        Engine(isp, prop)


def test_maneuver_rejects_non_finite():
    with pytest.raises(ValueError):
        Maneuver(float("nan"))
    with pytest.raises(ValueError):
        Maneuver(0.0, prograde=float("inf"))
    assert Maneuver(0.0, 3.0, 4.0, 0.0).dv == 5.0


def test_burn_frame_circular():
    f, degenerate = burn_frame(np.array([7e6, 0, 0.0]), np.array([0, 7.5e3, 0.0]))
    np.testing.assert_allclose(f, [[0, 1, 0], [0, 0, 1], [1, 0, 0]], atol=1e-12)
    assert not degenerate


def test_burn_frame_is_right_handed():
    rng = np.random.default_rng(1)
    r, v = rng.normal(size=3) * 7e6, rng.normal(size=3) * 7e3
    f, degenerate = burn_frame(r, v)
    assert not degenerate
    assert np.linalg.det(f) == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(f @ f.T, np.eye(3), atol=1e-12)


def test_burn_frame_zero_velocity_falls_back():
    f, degenerate = burn_frame(np.array([7e6, 0, 0.0]), np.zeros(3))
    assert degenerate
    np.testing.assert_allclose(f[0], [1, 0, 0])
    np.testing.assert_allclose(f @ f.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(f) == pytest.approx(1.0, abs=1e-12)


def test_burn_frame_zero_r_and_v_is_defined():
    f, degenerate = burn_frame(np.zeros(3), np.zeros(3))
    assert degenerate
    assert np.all(np.isfinite(f))
    np.testing.assert_allclose(f @ f.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(f) == pytest.approx(1.0, abs=1e-12)


def test_burn_frame_zero_r_with_velocity_is_defined():
    f, degenerate = burn_frame(np.zeros(3), np.array([0, 0, 7e3]))
    assert degenerate
    np.testing.assert_allclose(f[0], [0, 0, 1])
    np.testing.assert_allclose(f @ f.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(f) == pytest.approx(1.0, abs=1e-12)


def test_burn_frame_parallel_r_v_falls_back():
    f, degenerate = burn_frame(np.array([0, 0, 7e6]), np.array([0, 0, 7e3]))
    assert degenerate
    np.testing.assert_allclose(f @ f.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(f) == pytest.approx(1.0, abs=1e-12)


def test_engine_only_on_test_particles():
    with pytest.raises(ValueError, match="only satellites and asteroids"):
        Body("Earth", BodyKind.PLANET, 6e24, engine=Engine(300.0, 10.0))
    Body("Sat", BodyKind.SATELLITE, 1000.0, engine=Engine(300.0, 10.0))


def test_propellant_must_be_below_mass():
    with pytest.raises(ValueError, match="propellant must be less"):
        Body("Sat", BodyKind.SATELLITE, 100.0, engine=Engine(300.0, 100.0))


def test_maneuvers_kept_sorted():
    b = Body("Sat", BodyKind.SATELLITE, 100.0, maneuvers=[Maneuver(5.0), Maneuver(1.0)])
    assert [m.time for m in b.maneuvers] == [1.0, 5.0]


@pytest.mark.parametrize("value", [1e200, -1e200, 1.0000001e7])
def test_maneuver_rejects_huge_components(value):
    for field in ("prograde", "normal", "radial"):
        with pytest.raises(ValueError, match="at most 10,000 km/s"):
            Maneuver(0.0, **{field: value})


def test_maneuver_dv_survives_the_largest_allowed_components():
    m = Maneuver(0.0, 1e7, 1e7, -1e7)
    assert m.dv == pytest.approx(1e7 * math.sqrt(3))
