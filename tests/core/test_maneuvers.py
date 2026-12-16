import math

import numpy as np
import pytest

from spacesim.core.bodies import Body
from spacesim.core.maneuvers import apply_burn, schedule
from spacesim.core.propulsion import G0, Engine, Maneuver, delta_v_remaining
from spacesim.core.units import M_EARTH, R_EARTH, G
from spacesim.core.world import World

R0 = 7.0e6


@pytest.fixture
def setup():
    w = World()
    earth = w.add(Body("Earth", "planet", M_EARTH, R_EARTH), [0, 0, 0], [0, 0, 0])
    v = math.sqrt(G * M_EARTH / R0)
    sat = w.add(
        Body("Sat", "satellite", 1000.0, parent_id=earth, engine=Engine(300, 400)),
        [R0, 0, 0],
        [0, v, 0],
    )
    return w, earth, sat


def rel_v(w, sat):
    return np.linalg.norm(w.vel[w.index_of(sat)])


def test_prograde_burn_adds_speed_along_velocity(setup):
    w, _, sat = setup
    v0, p0 = rel_v(w, sat), w.pos[w.index_of(sat)].copy()
    apply_burn(w, sat, 100.0, 0.0, 0.0)
    assert rel_v(w, sat) == pytest.approx(v0 + 100.0, abs=1e-6)
    assert np.array_equal(w.pos[w.index_of(sat)], p0)


def test_burn_consumes_propellant_by_rocket_equation(setup):
    w, _, sat = setup
    apply_burn(w, sat, 100.0, 0.0, 0.0)
    expected = 1000 * math.exp(-100 / (300 * G0))
    body = w.get(sat)
    assert body.mass == pytest.approx(expected)
    assert body.engine.propellant == pytest.approx(400 - (1000 - expected))


def test_burn_cut_short_when_out_of_propellant(setup):
    w, _, sat = setup
    before = delta_v_remaining(1000.0, w.get(sat).engine)
    ev = apply_burn(w, sat, 10000.0, 0.0, 0.0)
    assert ev.applied == pytest.approx(before)
    assert ev.cut_short
    assert w.get(sat).engine.propellant == pytest.approx(0.0, abs=1e-9)
    assert "burn cut short: out of propellant" in ev.text


def test_zero_propellant_burn_applies_nothing(setup):
    w, _, sat = setup
    w.get(sat).engine.propellant = 0.0
    v0 = w.vel.copy()
    ev = apply_burn(w, sat, 50.0, 0.0, 0.0)
    assert ev.applied == 0.0 and np.array_equal(w.vel, v0)


def test_burn_without_engine_applies_nothing(setup):
    w, _, sat = setup
    w.get(sat).engine = None
    v0 = w.vel.copy()
    ev = apply_burn(w, sat, 50.0, 0.0, 0.0)
    assert ev.applied == 0.0 and np.array_equal(w.vel, v0)
    assert w.get(sat).mass == 1000.0


def test_burn_moves_children_too(setup):
    w, _, sat = setup
    child = w.add(Body("Child", "asteroid", 1.0, parent_id=sat), w.pos[w.index_of(sat)] + [10, 0, 0], w.vel[w.index_of(sat)])
    rel0 = w.pos[w.index_of(child)] - w.pos[w.index_of(sat)]
    relv0 = w.vel[w.index_of(child)] - w.vel[w.index_of(sat)]
    apply_burn(w, sat, 100.0, 0.0, 0.0)
    assert np.allclose(w.pos[w.index_of(child)] - w.pos[w.index_of(sat)], rel0)
    assert np.allclose(w.vel[w.index_of(child)] - w.vel[w.index_of(sat)], relv0)


def test_schedule_keeps_time_order():
    b = Body("S", "satellite", 10.0)
    for t, p in ((30, 1), (10, 2), (20, 3), (10, 4)):
        schedule(b, Maneuver(t, prograde=p))
    assert [(m.time, m.prograde) for m in b.maneuvers] == [(10, 2), (10, 4), (20, 3), (30, 1)]


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("slot", [0, 1, 2])
def test_burn_rejects_non_finite(setup, bad, slot):
    w, _, sat = setup
    pos, vel = w.pos.copy(), w.vel.copy()
    mass, prop = w.get(sat).mass, w.get(sat).engine.propellant
    comps = [10.0, 0.0, 0.0]
    comps[slot] = bad
    with pytest.raises(ValueError, match="burn components must be finite numbers"):
        apply_burn(w, sat, *comps)
    assert np.array_equal(w.pos, pos) and np.array_equal(w.vel, vel)
    assert w.get(sat).mass == mass and w.get(sat).engine.propellant == prop


def test_degenerate_frame_burn_still_happens(setup):
    w, earth, sat = setup
    w.vel[w.index_of(sat)] = w.vel[w.index_of(earth)]
    ev = apply_burn(w, sat, 50.0, 0.0, 0.0)
    dv = w.vel[w.index_of(sat)] - w.vel[w.index_of(earth)]
    r_hat = w.pos[w.index_of(sat)] - w.pos[w.index_of(earth)]
    r_hat /= np.linalg.norm(r_hat)
    assert np.linalg.norm(dv) == pytest.approx(50.0)
    assert np.allclose(dv, 50.0 * r_hat)
    assert ev.fallback_frame and ev.applied == pytest.approx(50.0)
    assert ev.text.endswith(" (direction undefined, used a fallback frame)")


def _orbit_world(e=0.0, inc=0.0, argp=0.0, nu=0.3):
    from spacesim.core.kepler import OrbitalElements, elements_to_state

    w = World()
    earth = w.add(Body("Earth", "planet", M_EARTH, R_EARTH), [0, 0, 0], [0, 0, 0])
    a = 8.0e6
    el = OrbitalElements(p=a * (1 - e**2), e=e, i=inc, raan=0.4, argp=argp, nu=nu)
    r, v = elements_to_state(G * (M_EARTH + 1000.0), el)
    sat = w.add(Body("Sat", "satellite", 1000.0, parent_id=earth, engine=Engine(300, 400)), r, v)
    return w, earth, sat


def test_node_time_next_apoapsis():
    from spacesim.core.hierarchy import osculating_elements
    from spacesim.core.maneuvers import NodeAt, node_time
    from spacesim.core.simulation import Simulation

    w, _, sat = _orbit_world(e=0.2)
    t = node_time(w, sat, NodeAt.APOAPSIS)
    assert t > w.time
    Simulation(w, max_dt=5.0).run_until(t, 100000)
    _, el = osculating_elements(w, sat)
    assert abs(math.remainder(el.nu - math.pi, 2 * math.pi)) < 1e-3


def test_node_time_ascending_node():
    from spacesim.core.maneuvers import NodeAt, node_time
    from spacesim.core.simulation import Simulation

    w, earth, sat = _orbit_world(e=0.1, inc=math.radians(30), argp=0.7)
    t = node_time(w, sat, NodeAt.ASCENDING)
    Simulation(w, max_dt=2.0).run_until(t, 100000)
    row = w.index_of(sat)
    assert abs(w.pos[row][2] - w.pos[w.index_of(earth)][2]) < 2e3
    assert w.vel[row][2] > 0.0


def test_node_time_in_and_descending():
    from spacesim.core.maneuvers import NodeAt, node_time

    w, _, sat = _orbit_world(e=0.1, inc=0.5)
    assert node_time(w, sat, NodeAt.IN, 123.0) == w.time + 123.0
    assert node_time(w, sat, NodeAt.DESCENDING) > w.time


@pytest.mark.parametrize(
    "case, message",
    [
        ("noprimary", "no primary to measure the orbit against"),
        ("open", "orbit is open"),
        ("equatorial", "orbit is equatorial"),
        ("duration", "duration must be > 0"),
    ],
)
def test_node_time_errors(case, message):
    from spacesim.core.maneuvers import NodeAt, node_time

    if case == "noprimary":
        w = World()
        s = w.add(Body("Sat", "satellite", 1000.0), [7e6, 0, 0], [0, 7e3, 0])
        args = (w, s, NodeAt.PERIAPSIS)
    elif case == "open":
        w = World()
        w.add(Body("Earth", "planet", M_EARTH, R_EARTH), [0, 0, 0], [0, 0, 0])
        s = w.add(Body("Sat", "satellite", 1000.0), [7e6, 0, 0], [0, 12e3, 0])
        args = (w, s, NodeAt.APOAPSIS)
    elif case == "equatorial":
        w, _, s = _orbit_world(e=0.1, inc=0.0)
        args = (w, s, NodeAt.ASCENDING)
    else:
        w, _, s = _orbit_world()
        args = (w, s, NodeAt.IN, 0.0)
    with pytest.raises(ValueError, match=message):
        node_time(*args)


def test_planned_delta_v_sums_nodes(setup):
    from spacesim.core.maneuvers import planned_delta_v

    w, _, sat = setup
    body = w.get(sat)
    assert planned_delta_v(body) == 0.0
    schedule(body, Maneuver(10.0, prograde=3.0, normal=4.0))
    schedule(body, Maneuver(20.0, radial=5.0))
    assert planned_delta_v(body) == pytest.approx(10.0)


def test_apply_burn_rejects_huge_delta_v_without_overflow(setup):
    w, sat = setup[0], setup[-1]
    with pytest.raises(ValueError, match="at most 10,000 km/s"):
        apply_burn(w, sat, 1e200, 0.0, 0.0)
