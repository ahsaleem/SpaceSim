import pytest

from spacesim.core.simulation import Simulation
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
