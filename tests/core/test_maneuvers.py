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
