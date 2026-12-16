import numpy as np

from spacesim.core.scenario import load_scenario
from spacesim.render.trails import Trails


def test_trail_is_relative_to_parent_and_bounded():
    sim = load_scenario("scenarios/earth_moon.toml").simulation
    sim.time_warp = 1e4
    w = sim.world
    t = Trails(capacity=10)
    iss = w.find("ISS").id
    earth = w.find("Earth").id
    for _ in range(400):
        sim.advance(0.016)
        t.record(w)
    pts = t.points(iss)
    assert 2 <= len(pts) <= 10
    np.testing.assert_allclose(np.linalg.norm(pts, axis=1), 6.778e6, rtol=0.01)
    current = w.pos[w.index_of(iss)] - w.pos[w.index_of(earth)]
    assert np.linalg.norm(pts[-1] - current) < 2 * np.pi * 6.778e6 / 10 * 1.1  # one interval


def test_forget():
    sim = load_scenario("scenarios/earth_moon.toml").simulation
    t = Trails()
    t.record(sim.world)
    bid = sim.world.find("ISS").id
    t.forget(bid)
    assert len(t.points(bid)) == 0


def test_unknown_id_is_empty():
    assert Trails().points(12345).shape == (0, 3)


def test_ring_is_oldest_first_after_wrapping():
    sim = load_scenario("scenarios/earth_moon.toml").simulation
    w = sim.world
    t = Trails(capacity=4)
    iss = w.find("ISS").id
    for _ in range(9):
        w.time += 1e6  # far more than any interval: every record stores a sample
        w.pos[w.index_of(iss)] += 1.0
        t.record(w)
    xs = t.points(iss)[:, 0]
    assert len(xs) == 4
    assert np.all(np.diff(xs) == 1.0)


def test_interval_cached_until_parent_changes():
    sim = load_scenario("scenarios/earth_moon.toml").simulation
    w = sim.world
    t = Trails(capacity=10)
    iss = w.find("ISS")
    t.record(w)
    first = t.interval(iss.id)
    assert first < 600.0  # closed orbit: period / capacity
    w.vel[w.index_of(iss.id)] *= 1.1  # a different orbit, but the same parent
    w.invalidate()
    w.time += 1e6
    t.record(w)
    assert t.interval(iss.id) == first  # cached
    iss.parent_id = w.find("Moon").id
    t.record(w)
    assert t.interval(iss.id) != first  # recomputed
    assert len(t.points(iss.id)) == 1  # the ring restarted for the new parent


def test_orbit_polyline_passes_through_every_planet():  # final review I2
    from spacesim.core.hierarchy import osculating_elements
    from spacesim.core.kepler import conic_points

    w = load_scenario("scenarios/solar_system.toml").simulation.world
    for body in w.bodies:
        osc = osculating_elements(w, body.id)
        if osc is None:
            continue
        primary_id, el = osc
        pts = conic_points(el, 256) + w.pos[w.index_of(primary_id)]
        gap = np.linalg.norm(pts - w.pos[w.index_of(body.id)], axis=1).min()
        assert gap < 0.01 * body.radius, body.name
