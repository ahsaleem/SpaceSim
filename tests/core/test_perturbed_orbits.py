import math

import numpy as np
import pytest

from spacesim.core.bodies import EARTH_J2, Body, BodyKind
from spacesim.core.collisions import CollisionEvent
from spacesim.core.kepler import OrbitalElements, elements_to_state, state_to_elements
from spacesim.core.perturbations import density
from spacesim.core.prediction import Predictor
from spacesim.core.simulation import Simulation
from spacesim.core.units import G
from spacesim.core.world import World

M_EARTH = 5.972e24
R_EARTH = 6.371e6
MU = G * M_EARTH
DAY = 86400.0


def earth_sat(alt, *, j2=0.0, atmosphere=False, drag=0.01, inc=0.0, vel_scale=1.0):
    w = World()
    w.add(Body("Earth", BodyKind.PLANET, M_EARTH, R_EARTH, j2=j2, atmosphere=atmosphere),
          [0, 0, 0], [0, 0, 0])
    a = R_EARTH + alt
    r, v = elements_to_state(MU, OrbitalElements.from_a(a, 0.0, inc))
    sat = w.add(Body("s", BodyKind.SATELLITE, 1.0, drag=drag), r, v * vel_scale)
    return w, sat, a


def sma(w, sat):
    row = w.index_of(sat)
    el = state_to_elements(MU, w.pos[row] - w.pos[0], w.vel[row] - w.vel[0])
    return el.a


def test_nodal_regression_matches_j2_theory():
    inc = math.radians(51.6)
    w, sat, a = earth_sat(400e3, j2=EARTH_J2, inc=inc)
    sim = Simulation(w, max_dt=10.0)
    times, raans = [], []
    for k in range(int(DAY / 600) + 1):
        sim.run_until(k * 600.0, 10**6)
        row = w.index_of(sat)
        el = state_to_elements(MU, w.pos[row], w.vel[row])
        times.append(w.time)
        raans.append(el.raan)
    raans = np.unwrap(raans)
    rate = np.polyfit(times, raans, 1)[0]
    n = math.sqrt(MU / a**3)
    theory = -1.5 * n * EARTH_J2 * (R_EARTH / a) ** 2 * math.cos(inc)  # circular: p = a
    assert rate == pytest.approx(theory, rel=0.02)


def test_drag_decays_300km_orbit():
    w, sat, a0 = earth_sat(300e3, atmosphere=True, drag=0.01)
    sim = Simulation(w, max_dt=10.0)
    period = 2 * math.pi * math.sqrt(a0**3 / MU)
    sim.run_until(DAY - period, 10**6)
    samples = []
    for k in range(1, 61):
        sim.run_until(DAY - period + period * k / 60, 10**6)
        samples.append(sma(w, sat))
    drop = a0 - float(np.mean(samples))
    expected = float(density(300e3)) * 0.01 * math.sqrt(MU * a0) * DAY
    assert abs(drop - expected) < 0.25 * expected, (drop, expected)


def test_high_orbit_unaffected_by_drag():
    results = []
    for on in (True, False):
        w, sat, _ = earth_sat(3.0e6, atmosphere=True)
        sim = Simulation(w, max_dt=10.0, perturbations=on)
        sim.run_until(DAY, 10**6)
        results.append(sma(w, sat))
    assert abs(results[0] - results[1]) < 1.0


def test_reentry_ends_in_collision():
    w, _sat, _ = earth_sat(120e3, atmosphere=True, drag=0.05)
    sim = Simulation(w, max_dt=10.0)
    n = sim.run_until(DAY, 200_000)
    assert n < 200_000
    hits = [e for e in sim.events if isinstance(e, CollisionEvent)]
    assert len(hits) == 1 and hits[0].absorber_name == "Earth"
    assert np.all(np.isfinite(w.pos)) and np.all(np.isfinite(w.vel))
    assert hits[0].time < DAY


def test_toggle_drops_cached_acceleration():
    w, _, _ = earth_sat(300e3, j2=EARTH_J2, atmosphere=True)
    sim = Simulation(w, max_dt=10.0)
    sim.step(10.0)
    sim.perturbations = False
    assert w.acc_cache is None
    ref = Simulation(w.copy(), max_dt=10.0, perturbations=False)
    ref.world.acc_cache = None
    sim.step(10.0)
    ref.step(10.0)
    assert np.array_equal(w.pos, ref.world.pos)
    assert np.array_equal(w.vel, ref.world.vel)


def test_no_perturbing_bodies_bit_identical():
    w = World()
    earth = w.add(Body("Earth", BodyKind.PLANET, M_EARTH, R_EARTH), [0, 0, 0], [0, 0, 0])
    r, v = elements_to_state(MU, OrbitalElements.from_a(7.0e6, 0.1, 0.5))
    w.add(Body("s", BodyKind.SATELLITE, 1.0, parent_id=earth), r, v)
    moon = w.add(Body("Moon", BodyKind.MOON, 7.3e22, 1.737e6, parent_id=earth),
                 [3.844e8, 0, 0], [0, 1022.0, 0])
    assert moon is not None
    runs = []
    for on in (True, False):
        c = Simulation(w.copy(), max_dt=10.0, perturbations=on)
        for _ in range(1000):
            c.step(10.0)
        runs.append(c.world)
    assert np.array_equal(runs[0].pos, runs[1].pos)
    assert np.array_equal(runs[0].vel, runs[1].vel)


def test_prediction_matches_live_with_perturbations():
    w, sat, _ = earth_sat(300e3, j2=EARTH_J2, atmosphere=True, drag=0.01, inc=0.9)
    sim = Simulation(w, max_dt=5.0)
    p = Predictor(sim, sat)
    assert p.sim.perturbations is True
    for _ in range(1000):
        if p.advance(10.0):
            break
    path = p.path
    live = Simulation(w.copy(), max_dt=5.0)
    k = len(path.times) // 2
    live.run_until(path.times[k], 10**6)
    row = live.world.index_of(sat)
    expected = live.world.pos[row] - live.world.pos[0]
    assert np.array_equal(path.offsets[k], expected)


def test_iss_tracks_sgp4_better_with_perturbations():
    from datetime import timedelta

    from spacesim.core.tle import parse_tle_text, tle_drag, tle_epoch, tle_state

    iss = (
        "ISS (ZARYA)\n"
        "1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927\n"
        "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537\n"
    )
    rec = parse_tle_text(iss)[0][0]
    epoch = tle_epoch(rec)
    r0, v0 = tle_state(rec, epoch)
    t_end = 3 * DAY
    r_ref, _ = tle_state(rec, epoch + timedelta(seconds=t_end))

    def final_error(perturbations):
        w = World()
        w.add(Body("Earth", BodyKind.PLANET, M_EARTH, R_EARTH, j2=EARTH_J2, atmosphere=True,
                   rotation_period=86164.1), [0, 0, 0], [0, 0, 0])
        sat = w.add(Body("ISS", BodyKind.SATELLITE, 1.0, drag=tle_drag(rec)), r0, v0)
        Simulation(w, max_dt=10.0, perturbations=perturbations).run_until(t_end, 10**6)
        return float(np.linalg.norm(w.pos[w.index_of(sat)] - r_ref))

    err_on = final_error(True)
    err_off = final_error(False)
    print(f"ISS 3-day error vs SGP4: perturbed {err_on / 1e3:.1f} km, plain {err_off / 1e3:.1f} km")
    assert err_on < 200e3
    assert err_off >= 10 * err_on


def test_high_drag_reentry_burns_up_quickly():
    w, _sat, _ = earth_sat(120e3, atmosphere=True, drag=12.7)
    sim = Simulation(w, max_dt=10.0)
    n = sim.run_until(DAY, 20_000)
    assert n < 20_000
    hits = [e for e in sim.events if isinstance(e, CollisionEvent)]
    assert len(hits) == 1 and hits[0].absorber_name == "Earth"


def test_no_burnup_when_perturbations_off():
    w, sat, _ = earth_sat(90e3, atmosphere=True, drag=0.01)
    sim = Simulation(w, max_dt=1.0, perturbations=False)
    for _ in range(10):
        sim.step(1.0)
    assert w.get(sat) is not None
    assert not [e for e in sim.events if isinstance(e, CollisionEvent)]


def test_drag_cap_skips_trial_steps(monkeypatch):
    from spacesim.core import simulation

    w, _sat, _ = earth_sat(100e3, atmosphere=True, drag=12.7)
    sim = Simulation(w, max_dt=10.0)
    calls = []
    real = simulation.leapfrog
    monkeypatch.setattr(simulation, "leapfrog", lambda *a, **k: (calls.append(1), real(*a, **k)))
    dt = sim.next_dt(1e9)
    assert dt < 10.0
    assert calls == []
