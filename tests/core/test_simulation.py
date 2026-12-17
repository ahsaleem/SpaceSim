import math

import numpy as np
import pytest

from spacesim.core.bodies import Body
from spacesim.core.hierarchy import osculating_elements
from spacesim.core.maneuvers import BurnEvent, apply_burn, schedule
from spacesim.core.propulsion import Engine, Maneuver
from spacesim.core.simulation import Simulation
from spacesim.core.units import M_EARTH, R_EARTH, G
from spacesim.core.world import World
from tests.core.test_integrators import two_body


def make_sim(**kw):
    w, _ = two_body(0.0)
    return Simulation(w, **kw)


def test_advance_substeps():
    sim = make_sim(max_dt=10.0)
    sim.time_warp = 1000
    assert sim.advance(0.016) == 2
    assert sim.world.time == pytest.approx(16.0)
    assert not sim.warp_limited and sim.effective_warp == pytest.approx(1000)


def test_absurd_warp_is_capped_not_frozen():  # Review Focus 4
    sim = make_sim(max_dt=10.0, max_substeps=50)
    sim.time_warp = 1e12
    assert sim.advance(0.016) == 50
    assert sim.warp_limited and sim.world.time == pytest.approx(500.0)


def test_paused_does_nothing():
    sim = make_sim()
    sim.paused = True
    assert sim.advance(0.016) == 0 and sim.world.time == 0.0


def test_long_frame_is_clamped():
    sim = make_sim(max_dt=10.0)
    sim.time_warp = 100
    sim.advance(5.0)
    assert sim.world.time == pytest.approx(25.0)


def test_total_energy_counts_massive_bodies_only():
    from spacesim.core.bodies import Body
    from spacesim.core.units import G
    from spacesim.core.world import World

    w = World()
    w.add(Body("A", "planet", 2.0e20, 1.0), [0, 0, 0], [0, 0, 0])
    w.add(Body("B", "planet", 3.0e20, 1.0), [1e6, 0, 0], [0, 10, 0])
    w.add(Body("S", "satellite", 1e3, 1.0), [5e5, 0, 0], [0, 1e4, 0])
    expected = 0.5 * 3.0e20 * 100 - G * 2.0e20 * 3.0e20 / 1e6
    assert Simulation(w).total_energy() == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("warp", [0.0, -1.0, -1e9])
def test_zero_or_negative_warp_does_nothing(warp):  # review I5
    sim = make_sim()
    sim.time_warp = warp
    assert sim.advance(0.016) == 0 and sim.world.time == 0.0 and sim.effective_warp == 0.0


@pytest.mark.parametrize("kw", [{"max_dt": 0.0}, {"max_substeps": 0}])
def test_invalid_clock_settings_rejected(kw):  # review I5
    with pytest.raises(ValueError):
        make_sim(**kw)


def test_wall_budget_stops_substepping_early():  # review I2
    sim = make_sim(max_dt=10.0)
    sim.time_warp = 1e9
    assert sim.advance(0.016, wall_budget=0.0) == 1
    assert sim.warp_limited


def test_close_encounter_is_resolved():  # review I3
    from spacesim.core.bodies import Body
    from spacesim.core.units import DAY, M_SUN
    from spacesim.core.world import World

    w = World()
    w.add(Body("A", "star", M_SUN, 1e3), [0, 0, 0], [0, 0, 0])
    w.add(Body("B", "star", M_SUN, 1e3), [-1e12, 2.5e10, 0], [3e4, 0, 0])  # periapsis ~1e9 m
    sim = Simulation(w, max_dt=DAY, max_substeps=500)
    sim.time_warp = 1e12
    e0 = sim.total_energy()
    while sim.world.time < 6.7e7:
        sim.advance(0.25)
    assert abs((sim.total_energy() - e0) / e0) < 1e-3


R0 = 7.0e6


def orbit_world(n_sats=1):
    w = World()
    earth = w.add(Body("Earth", "planet", M_EARTH, R_EARTH), [0, 0, 0], [0, 0, 0])
    v = math.sqrt(G * M_EARTH / R0)
    sats = [
        w.add(
            Body(f"Sat{k}", "satellite", 1000.0, parent_id=earth, engine=Engine(300, 400)),
            [R0, 0, 0],
            [0, v, 0],
        )
        for k in range(n_sats)
    ]
    return w, earth, sats


def burns(sim):
    return [e for e in sim.events if isinstance(e, BurnEvent)]


def test_node_fires_at_exact_time():
    w, _, (sat,) = orbit_world()
    schedule(w.get(sat), Maneuver(12.345, prograde=50.0))
    sim = Simulation(w, max_dt=10.0)
    sim.run_until(20.0, 1000)
    assert [e.time for e in burns(sim)] == [12.345]
    assert w.time == 20.0
    ref, _, (rsat,) = orbit_world()
    rs = Simulation(ref, max_dt=10.0)
    rs.step(10.0)
    rs.step(2.345)
    apply_burn(ref, rsat, 50.0, 0.0, 0.0)
    rs.step(7.655)
    np.testing.assert_allclose(w.pos, ref.pos, atol=1e-6)
    np.testing.assert_allclose(w.vel, ref.vel, atol=1e-6)
    assert not w.get(sat).maneuvers


def test_nodes_same_time_fire_once_in_order():
    w, _, (a, b) = orbit_world(2)
    schedule(w.get(b), Maneuver(5.0, prograde=1.0))
    schedule(w.get(a), Maneuver(5.0, prograde=2.0))
    schedule(w.get(a), Maneuver(5.0, prograde=3.0))
    sim = Simulation(w, max_dt=10.0)
    sim.run_until(10.0, 100)
    assert [(e.body_id, e.wanted) for e in burns(sim)] == [(a, 2.0), (a, 3.0), (b, 1.0)]
    sim.run_until(20.0, 100)
    assert len(burns(sim)) == 3


def test_node_at_current_time_fires_without_stalling():
    w, _, (sat,) = orbit_world()
    w.time = 100.0
    schedule(w.get(sat), Maneuver(100.0, prograde=5.0))
    sim = Simulation(w, max_dt=10.0)
    n = sim.run_until(130.0, 100)
    assert len(burns(sim)) == 1 and burns(sim)[0].time == 100.0
    assert w.time == 130.0 and n == 3


def test_advance_never_steps_past_node():
    w, _, (sat,) = orbit_world()
    schedule(w.get(sat), Maneuver(1234.5, prograde=5.0))
    sim = Simulation(w, max_dt=10.0, max_substeps=5000)
    sim.time_warp = 1e5
    sim.advance(0.25)
    assert [e.time for e in burns(sim)] == [1234.5]
    assert w.time == pytest.approx(25000.0)


def test_pause_before_burn_stops_then_fires_on_resume():
    w, _, (sat,) = orbit_world()
    schedule(w.get(sat), Maneuver(15.0, prograde=5.0))
    sim = Simulation(w, max_dt=10.0, pause_before_burn=True)
    sim.run_until(40.0, 100)
    assert sim.paused and w.time == 15.0 and not burns(sim)
    assert len(w.get(sat).maneuvers) == 1
    sim.paused = False
    sim.run_until(40.0, 100)
    assert len(burns(sim)) == 1 and w.time == 40.0 and not sim.paused


def test_vanished_craft_has_no_nodes_left():
    w, _, (sat,) = orbit_world()
    w.pos[w.index_of(sat)] = [R_EARTH * 0.5, 0, 0]
    w.vel[w.index_of(sat)] = 0.0
    w.invalidate()
    schedule(w.get(sat), Maneuver(500.0, prograde=5.0))
    sim = Simulation(w, max_dt=10.0)
    sim.run_until(600.0, 1000)
    assert not burns(sim) and w.time == 600.0


def test_hohmann_transfer_reaches_geo():
    mu = G * M_EARTH
    r1, r2 = R0, 4.2164e7
    v1 = math.sqrt(mu / r1)
    dv1 = v1 * (math.sqrt(2 * r2 / (r1 + r2)) - 1)
    dv2 = math.sqrt(mu / r2) * (1 - math.sqrt(2 * r1 / (r1 + r2)))
    T = math.pi * math.sqrt(((r1 + r2) / 2) ** 3 / mu)
    w = World()
    earth = w.add(Body("Earth", "planet", M_EARTH, R_EARTH), [0, 0, 0], [0, 0, 0])
    sat = w.add(
        Body("Sat", "satellite", 1000.0, parent_id=earth, engine=Engine(320, 800)),
        [r1, 0, 0],
        [0, v1, 0],
    )
    schedule(w.get(sat), Maneuver(60.0, prograde=dv1))
    schedule(w.get(sat), Maneuver(60.0 + T, prograde=dv2))
    sim = Simulation(w, max_dt=10.0)
    sim.run_until(60.0 + T + 60.0, 10000)
    assert len(burns(sim)) == 2 and w.time == 60.0 + T + 60.0
    _, el = osculating_elements(w, sat)
    a = el.p / (1 - el.e**2)
    assert abs(a - r2) / r2 < 0.005 and el.e < 0.01


def test_floor_step_never_crosses_node():
    w, _, (sat,) = orbit_world()
    schedule(w.get(sat), Maneuver(100.0, prograde=1.0))
    schedule(w.get(sat), Maneuver(100.002, prograde=1.0))
    sim = Simulation(w, max_dt=3600.0)
    sim.run_until(100.001, 100)
    assert [e.time for e in burns(sim)] == [100.0, 100.002]


def test_near_node_at_large_time_is_integrated_not_jumped():
    w, _, (sat,) = orbit_world()
    w.time = 1e8
    schedule(w.get(sat), Maneuver(1e8 + 0.05, prograde=1.0))
    sim = Simulation(w, max_dt=10.0)
    before = w.pos[w.index_of(sat)].copy()
    n = sim.run_until(1e8 + 0.05, 10)
    moved = np.linalg.norm(w.pos[w.index_of(sat)] - before)
    assert n == 1 and burns(sim)[0].time == 1e8 + 0.05
    assert moved == pytest.approx(math.sqrt(G * M_EARTH / R0) * 0.05, rel=1e-3)


def _energy_drift(sim, steps):
    e0 = sim.total_energy()
    sim.run_until(sim.world.time + 1e12, steps)
    return abs((sim.total_energy() - e0) / e0)


def test_energy_counts_j2_potential_earth_moon():
    from spacesim.core.scenario import load_scenario
    from spacesim.paths import SCENARIO_DIR

    sim = load_scenario(SCENARIO_DIR / "earth_moon.toml").simulation
    assert any(b.j2 > 0 for b in sim.world.bodies)
    sim.pause_before_burn = False
    for b in sim.world.bodies:
        b.drag = 0.0
    sim.world.invalidate()
    assert _energy_drift(sim, 1000) < 1e-10


def test_energy_counts_j2_potential_close_moon():
    from spacesim.core.bodies import EARTH_J2
    from spacesim.core.kepler import OrbitalElements, elements_to_state

    w = World()
    w.add(Body("Earth", "planet", M_EARTH, R_EARTH, j2=EARTH_J2, pole=(0, 0.3, 1)), [0, 0, 0], [0, 0, 0])
    mu = G * (M_EARTH + 7.3e22)
    r, v = elements_to_state(mu, OrbitalElements.from_a(8 * R_EARTH, 0.0, 0.7))
    w.add(Body("Moon", "moon", 7.3e22, 1.7e6), r, v)
    sim = Simulation(w, max_dt=10.0)  # circular: leapfrog's own energy error stays ~1e-12
    assert _energy_drift(sim, 1000) < 1e-10
