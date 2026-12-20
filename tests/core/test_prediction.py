import math
import time

import numpy as np
import pytest

from spacesim.core import prediction
from spacesim.core.belts import Belt
from spacesim.core.bodies import Body
from spacesim.core.kepler import OrbitalElements, elements_to_state
from spacesim.core.prediction import (
    MAX_PREDICTION_STEPS,
    Marker,
    MarkerKind,
    PredictedPath,
    Predictor,
)
from spacesim.core.propulsion import Engine, Maneuver
from spacesim.core.simulation import Simulation
from spacesim.core.units import M_EARTH, M_MOON, R_EARTH, G
from spacesim.core.world import World

R0 = 7.0e6


def earth_and_craft(r=R0, v=None, nodes=()):
    w = World()
    earth = w.add(Body("Earth", "planet", M_EARTH, R_EARTH), [0, 0, 0], [0, 0, 0])
    if v is None:
        v = [0.0, math.sqrt(G * M_EARTH / r), 0.0]
    craft = w.add(
        Body("Craft", "satellite", 1000.0, 1.0, parent_id=earth, engine=Engine(300, 400),
             maneuvers=list(nodes)),
        [r, 0, 0],
        v,
    )
    return w, earth, craft


def run_to_done(p: Predictor) -> PredictedPath:
    for _ in range(1000):
        if p.advance(10.0):
            return p.path
    raise AssertionError("prediction never finished")


def test_prediction_matches_live_simulation():
    w, earth, craft = earth_and_craft(nodes=[Maneuver(600.0, prograde=100.0)])
    # max_dt above horizon / PREDICTION_SAMPLES (~4.7 s) and below eta-limited steps (~46 s),
    # before and after the burn: both sims step 5 s
    p = Predictor(Simulation(w, max_dt=5.0), craft)
    assert p.sim.max_dt == 5.0
    path = run_to_done(p)
    assert p.sim.max_dt == 5.0

    live = Simulation(w.copy(), max_dt=5.0)
    live.run_until(600.0 + 1800.0, 10**6)
    lw = live.world
    expected = lw.pos[lw.index_of(craft)] - lw.pos[lw.index_of(earth)]
    k = path.times.index(2400.0)
    assert np.allclose(path.offsets[k], expected, rtol=0, atol=1e3)

    assert [m.kind for m in path.markers if m.kind is MarkerKind.NODE] == [MarkerKind.NODE]
    node = next(m for m in path.markers if m.kind is MarkerKind.NODE)
    assert node.time == 600.0
    assert set(path.segment) == {0, 1}
    # the node sample closes segment 0 and opens segment 1, so the drawn path has no gap
    at_node = [s for t, s in zip(path.times, path.segment, strict=True) if t == 600.0]
    assert at_node == [0, 1]


def test_prediction_periapsis_apoapsis_markers():
    a, e = 1.0e7, 0.3
    mu = G * (M_EARTH + 1000.0)
    r, v = elements_to_state(mu, OrbitalElements.from_a(a, e, nu=1.0))
    w, _, craft = earth_and_craft()
    w.pos[1], w.vel[1] = r, v
    w.invalidate()
    path = run_to_done(Predictor(Simulation(w), craft))

    pe = [m for m in path.markers if m.kind is MarkerKind.PERIAPSIS]
    ap = [m for m in path.markers if m.kind is MarkerKind.APOAPSIS]
    assert pe and ap
    for m in pe:
        assert np.linalg.norm(m.offset) == pytest.approx(a * (1 - e), rel=1e-3)
    for m in ap:
        assert np.linalg.norm(m.offset) == pytest.approx(a * (1 + e), rel=1e-3)
    assert all(m.kind in (MarkerKind.PERIAPSIS, MarkerKind.APOAPSIS) for m in path.markers)


def test_circular_orbit_has_no_noise_apsis_markers():
    w, _, craft = earth_and_craft()
    path = run_to_done(Predictor(Simulation(w), craft))
    assert len(path.markers) <= 4


def test_prediction_records_burn_orbit():
    w, _, craft = earth_and_craft()
    sim = Simulation(w)
    p = Predictor(sim, craft, extra=[Maneuver(w.time, prograde=500.0)])
    path = run_to_done(p)

    assert len(path.burns) == 1
    rec = path.burns[0]
    assert rec.time == 0.0 and rec.applied == pytest.approx(500.0) and not rec.cut_short
    assert rec.primary_name == "Earth" and rec.primary_radius == R_EARTH
    assert rec.periapsis == pytest.approx(R0, rel=1e-6)
    assert rec.apoapsis is not None and rec.apoapsis > R0 * 1.1
    assert path.markers[0].kind is MarkerKind.NODE and path.markers[0].time == 0.0
    # the burn fired at the start sample, so segment 0 is that sample alone
    assert path.segment[:2] == [0, 1] and set(path.segment[1:]) == {1}
    assert w.get(craft).maneuvers == []  # the extra node went on the copy only


def test_open_orbit_burn_record_has_no_apoapsis():
    w, _, craft = earth_and_craft()
    w.get(craft).engine = Engine(450, 900)
    p = Predictor(Simulation(w), craft, extra=[Maneuver(0.0, prograde=3500.0)])
    p.advance(0.01)
    rec = p.path.burns[0]
    assert rec.apoapsis is None and rec.periapsis == pytest.approx(R0, rel=1e-6)


def test_prediction_ends_with_impact_marker():
    w, _, craft = earth_and_craft(nodes=[Maneuver(300.0, prograde=-400.0)])
    path = run_to_done(Predictor(Simulation(w), craft))

    assert path.done
    last = path.markers[-1]
    assert last.kind is MarkerKind.IMPACT and last.body_name == "Earth"
    assert last.time > 300.0 and last.time >= path.times[-1]
    assert np.linalg.norm(last.offset) < R0


def test_prediction_marks_moon_encounter():
    w = World()
    earth = w.add(Body("Earth", "planet", M_EARTH, R_EARTH), [0, 0, 0], [0, 0, 0])
    d = 384_400e3
    v_moon = math.sqrt(G * (M_EARTH + M_MOON) / d)
    w.add(Body("Moon", "moon", M_MOON, 1.7374e6, parent_id=earth), [d, 0, 0], [0, v_moon, 0])
    # 100,000 km short of the Moon (its SOI is ~66,000 km), closing at 2 km/s
    craft = w.add(
        Body("Craft", "satellite", 1000.0, 1.0, parent_id=earth),
        [d - 1.0e8, 1.0e7, 0],
        [2000.0, v_moon, 0],
    )
    p = Predictor(Simulation(w), craft)
    assert p.path.reference_id == earth
    for _ in range(2000):
        if p.advance(0.05) or any(m.kind is MarkerKind.ENCOUNTER for m in p.path.markers):
            break
    enc = [m for m in p.path.markers if m.kind is MarkerKind.ENCOUNTER]
    assert enc and enc[0].body_name == "Moon"
    assert enc[0].time > 0.0


def test_predictor_copy_excludes_other_test_particles():
    w, _, craft = earth_and_craft()
    w.add(Body("Moon", "moon", M_MOON, 1.7374e6, parent_id=0), [3.844e8, 0, 0], [0, 1022, 0])
    for k in range(50):
        w.add(Body(f"Sat {k}", "satellite", 10.0, parent_id=0), [R0 + 1e5 * (k + 1), 0, 0],
              [0, 7000.0, 0])
    p = Predictor(Simulation(w), craft)
    names = [b.name for b in p.sim.world.bodies]
    assert names == ["Earth", "Craft", "Moon"]
    assert len(w) == 53


def test_predictor_copy_drops_belts():
    w, earth, craft = earth_and_craft()
    w.add_belt(Belt("Ring", earth, 2e7, 3e7, 100))
    p = Predictor(Simulation(w), craft)
    assert p.sim.world.belts == []
    assert len(w.belts) == 1  # the live world keeps its belt


def test_advance_respects_wall_budget(fake_clock):
    w, _, craft = earth_and_craft(r=4.0e8, v=[0, 1000.0, 0])
    p = Predictor(Simulation(w, max_dt=1.0), craft)
    fake_clock(0.001)  # every clock read costs 1 ms
    done = p.advance(0.004)
    steps = len(p.path.times) - 1
    assert done is False and not p.path.done
    assert 1 <= steps <= 4  # stops once the 4 ms are spent, at most one step over


def test_advance_wall_budget_real_clock_sanity():
    w, _, craft = earth_and_craft(r=4.0e8, v=[0, 1000.0, 0])
    for k in range(1000):
        w.add(Body(f"Sat {k}", "satellite", 10.0, parent_id=0), [R0 + 1e4 * (k + 1), 0, 0],
              [0, 7000.0, 0])
    p = Predictor(Simulation(w, max_dt=1.0), craft)
    started = time.perf_counter()
    p.advance(0.004)
    assert time.perf_counter() - started < 0.1  # coarse: 25x the budget


def test_step_cap_ends_prediction(monkeypatch):
    monkeypatch.setattr(prediction, "MAX_PREDICTION_STEPS", 300)
    w, _, craft = earth_and_craft()
    # a tiny eta forces steps far shorter than horizon / (cap / 2), so the cap binds first
    path = run_to_done(Predictor(Simulation(w, eta=1e-4), craft))
    assert path.done and len(path.times) == 300 + 1
    assert path.times[-1] < 1000.0  # far short of 1.5 periods (~8,700 s)


def test_live_world_untouched():
    w, _, craft = earth_and_craft(nodes=[Maneuver(600.0, prograde=100.0)])
    sim = Simulation(w)
    pos, vel, t = w.pos.copy(), w.vel.copy(), w.time
    nodes = list(w.get(craft).maneuvers)
    run_to_done(Predictor(sim, craft, extra=[Maneuver(1200.0, prograde=50.0)]))
    assert np.array_equal(w.pos, pos) and np.array_equal(w.vel, vel) and w.time == t
    assert w.get(craft).engine.propellant == 400.0 and w.get(craft).mass == 1000.0
    assert w.get(craft).maneuvers == nodes
    assert sim.events == []


def test_prediction_ends_when_reference_vanishes():
    w = World()
    w.add(Body("Earth", "planet", M_EARTH, R_EARTH), [0, 0, 0], [0, 0, 0])
    moon = w.add(Body("Moon", "moon", M_MOON, 1.7374e6, parent_id=0), [5.0e7, 0, 0],
                 [-5000.0, 0, 0])
    # orbits the Moon in the plane across its fall, so it never reaches Earth's surface
    v = math.sqrt(G * M_MOON / 3.0e6)
    craft = w.add(Body("Craft", "satellite", 1000.0, 1.0, parent_id=moon),
                  [5.0e7, 3.0e6, 0], [-5000.0, 0, v])
    p = Predictor(Simulation(w), craft)
    assert p.path.reference_id == moon
    path = run_to_done(p)
    assert path.done
    assert "Moon" not in [b.name for b in p.sim.world.bodies]
    assert path.times[-1] < p.sim.world.time
    assert not any(m.kind is MarkerKind.IMPACT for m in path.markers)


R_GEO = 42_164e3


def test_geo_prediction_finishes_in_few_steps():
    w, _, craft = earth_and_craft(r=R_GEO)
    path = run_to_done(Predictor(Simulation(w), craft))
    assert path.done
    assert len(path.times) - 1 <= 2_500  # steps; no burns, so one sample per step


def test_hohmann_prediction_reaches_horizon():
    mu = G * (M_EARTH + 1000.0)
    a_t = (R0 + R_GEO) / 2
    dv1 = math.sqrt(mu / R0) * (math.sqrt(R_GEO / a_t) - 1)
    dv2 = math.sqrt(mu / R_GEO) * (1 - math.sqrt(R0 / a_t))
    t2 = 600.0 + math.pi * math.sqrt(a_t**3 / mu)
    w, _, craft = earth_and_craft(
        nodes=[Maneuver(600.0, prograde=dv1), Maneuver(t2, prograde=dv2)]
    )
    w.get(craft).engine = Engine(450, 900)
    path = run_to_done(Predictor(Simulation(w, max_dt=1.0), craft))

    assert path.done and len(path.burns) == 2 and not path.burns[-1].cut_short
    last = path.burns[-1]
    a = (last.periapsis + last.apoapsis) / 2
    horizon = last.time + 1.5 * 2 * math.pi * math.sqrt(a**3 / mu)
    assert path.times[-1] >= 0.99 * horizon
    assert len(path.times) < MAX_PREDICTION_STEPS


def test_markers_compare_by_identity():
    a = Marker(MarkerKind.NODE, 1.0, np.zeros(3))
    b = Marker(MarkerKind.NODE, 1.0, np.zeros(3))
    assert a != b and {a, b} - {b} == {a}
    assert len({a, b, a}) == 2


def _apsis_markers(path):
    return [(m.kind, m.time) for m in path.markers if m.kind in (MarkerKind.PERIAPSIS, MarkerKind.APOAPSIS)]


def _eccentric(nodes, extra=(), e=0.3, nu=1.0):
    mu = G * (M_EARTH + 1000.0)
    r, v = elements_to_state(mu, OrbitalElements.from_a(1.0e7, e, nu=nu))
    w, _, craft = earth_and_craft(nodes=nodes)
    w.pos[1], w.vel[1] = r, v
    w.invalidate()
    return run_to_done(Predictor(Simulation(w), craft, extra))


def test_burn_off_apsis_gets_no_false_apsides_but_keeps_interior_ones():
    path = _eccentric([Maneuver(600.0, prograde=100.0)])
    marks = _apsis_markers(path)
    assert all(t != 600.0 for _, t in marks)
    assert any(k is MarkerKind.PERIAPSIS for k, _ in marks)  # the real interior Pe


def test_radial_burn_on_circular_orbit_gets_no_false_apsides():
    w, _, craft = earth_and_craft(nodes=[Maneuver(600.0, radial=300.0)])
    path = run_to_done(Predictor(Simulation(w), craft))
    # the closing sample of the circular segment 0 may carry both (hidden as near-circular);
    # the new segment's orbit has a lower Pe, so its opening sample is never an apsis
    assert not [m for m in path.markers if m.segment == 1 and m.time == 600.0
                and m.kind in (MarkerKind.PERIAPSIS, MarkerKind.APOAPSIS)]


def test_burn_at_path_start_never_labels_t0():
    path = _eccentric([], extra=[Maneuver(0.0, prograde=100.0)])
    assert all(t != path.times[0] for _, t in _apsis_markers(path))
