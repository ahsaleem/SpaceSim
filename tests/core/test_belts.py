import math
import time

import numpy as np
import pytest

from spacesim.core.belts import (
    MAX_BELT_COUNT,
    MAX_TOTAL_ROCKS,
    Belt,
    belt_elements,
    belt_positions,
    parent_state,
    sync_belt_mu,
)
from spacesim.core.bodies import Body
from spacesim.core.events import Notice
from spacesim.core.kepler import OrbitalElements, elements_to_state, mean_to_true
from spacesim.core.simulation import Simulation, drain_notices
from spacesim.core.units import AU, M_SUN
from spacesim.core.world import World

FLOAT32_REL = 1e-6  # position tolerance, relative to the orbit size, for the float32 Kepler solve


def sun_world() -> tuple[World, int]:
    w = World()
    sun = w.add(Body("Sun", "star", M_SUN, 7e8), [0, 0, 0], [0, 0, 0])
    return w, sun


def make(parent=0, **kw) -> Belt:
    args = {"name": "Main", "parent": parent, "inner": 2 * AU, "outer": 3 * AU, "count": 500}
    return Belt(**(args | kw))


@pytest.mark.parametrize(
    "field, value",
    [
        ("inner", 0.0), ("inner", -1.0), ("inner", math.nan), ("outer", 1.0 * AU),
        ("outer", math.inf), ("count", 0), ("count", MAX_BELT_COUNT + 1),
        ("max_e", -0.01), ("max_e", 0.31), ("max_e", math.nan),
        ("spread", -0.1), ("spread", math.pi / 2 + 0.01), ("spread", math.inf),
        ("tilt", -0.1), ("tilt", math.pi + 0.01), ("tilt", math.nan),
        ("parent", (1, 1)),
    ],
)
def test_belt_validation(field, value):
    with pytest.raises(ValueError, match=field):
        make(**{field: value})


def test_belt_validation_accepts_limits():
    make(max_e=0.3, spread=math.pi / 2, tilt=math.pi, count=MAX_BELT_COUNT)


def test_elements_deterministic_from_seed():
    a, b, c = make(seed=3), make(seed=3), make(seed=4)
    for key in ("a", "e", "i", "raan", "argp", "M0"):
        np.testing.assert_array_equal(belt_elements(a)[key], belt_elements(b)[key])
    assert not np.array_equal(belt_elements(a)["a"], belt_elements(c)["a"])
    assert belt_elements(a) is belt_elements(a)
    el = belt_elements(make(tilt=0.5, max_e=0.2))
    assert (el["a"] >= 2 * AU).all() and (el["a"] <= 3 * AU).all()
    assert (el["e"] >= 0).all() and (el["e"] <= 0.2).all()
    assert (el["i"] >= 0).all()  # relative to the (tilted) mean plane


def test_positions_on_kepler_orbits():
    w, _ = sun_world()
    w.time = 1.234e7
    belt = make(tilt=0.3, count=300)
    w.add_belt(belt)
    pos = belt_positions(w, belt)
    assert pos.shape == (300, 3)
    el = belt_elements(belt)
    r = np.linalg.norm(pos, axis=1)
    # the Newton solve runs in float32: ~1e-8 relative, kilometres at AU scale, far below a pixel
    assert (r >= el["a"] * (1 - el["e"]) * (1 - FLOAT32_REL)).all()
    assert (r <= el["a"] * (1 + el["e"]) * (1 + FLOAT32_REL)).all()
    k = 17
    n = math.sqrt(belt.mu / el["a"][k] ** 3)
    nu = mean_to_true((el["M0"][k] + n * w.time) % (2 * math.pi), el["e"][k])
    ref, _ = elements_to_state(
        belt.mu,
        OrbitalElements.from_a(el["a"][k], el["e"][k], el["i"][k], el["raan"][k], el["argp"][k], nu),
    )
    ct, st = math.cos(0.3), math.sin(0.3)  # elements are in the mean plane, tilted about x
    ref = np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]]) @ ref[:3]
    assert np.linalg.norm(pos[k] - ref) < FLOAT32_REL * np.linalg.norm(ref)


def test_mean_plane_normal_follows_tilt():
    w, _ = sun_world()
    belt = make(tilt=math.radians(30), count=4000, spread=0.05)
    w.add_belt(belt)
    pos = belt_positions(w, belt)
    normal = np.linalg.svd(pos - pos.mean(axis=0))[2][2]
    want = np.array([0.0, -math.sin(math.radians(30)), math.cos(math.radians(30))])
    angle = math.degrees(math.acos(min(1.0, abs(normal @ want))))
    assert angle < 2.0


def test_pair_parent_uses_barycentre_and_summed_mu():
    w = World()
    a = w.add(Body("A", "star", 2e30, 7e8), [-1e9, 0, 0], [0, 0, 0])
    b = w.add(Body("B", "star", 1e30, 7e8), [2e9, 0, 0], [0, 0, 0])
    belt = make(parent=(a, b), inner=1e11, outer=2e11)
    w.add_belt(belt)
    centre, mu = parent_state(w, belt)
    np.testing.assert_allclose(centre, [0, 0, 0], atol=1e-3)
    assert mu == pytest.approx(w.mu[0] + w.mu[1])
    assert belt.mu == pytest.approx(mu)
    el = belt_elements(belt)
    r = np.linalg.norm(belt_positions(w, belt), axis=1)
    assert (r <= el["a"] * (1 + el["e"]) * (1 + FLOAT32_REL)).all()


def test_positions_follow_moving_parent():
    w, _ = sun_world()
    belt = make()
    w.add_belt(belt)
    p0 = belt_positions(w, belt)
    w.pos[0] += [1e9, -2e9, 3e8]
    np.testing.assert_allclose(belt_positions(w, belt) - p0, [1e9, -2e9, 3e8] * np.ones((500, 1)), atol=1.0)


def test_total_rock_cap_enforced_by_add_belt():
    w, _ = sun_world()
    for k in range(2):
        w.add_belt(make(name=f"b{k}", count=MAX_BELT_COUNT, seed=k))
    w.add_belt(make(name="c", count=MAX_TOTAL_ROCKS - 2 * MAX_BELT_COUNT))
    with pytest.raises(ValueError, match="50,000"):
        w.add_belt(make(name="d", count=1))
    assert [b.id for b in w.belts] == [0, 1, 2]


def test_add_belt_rejects_missing_or_massless_parent():
    w, _ = sun_world()
    with pytest.raises(ValueError, match="parent"):
        w.add_belt(make(parent=99))
    s = w.add(Body("Sat", "satellite", 0.0, 1.0), [AU, 0, 0], [0, 0, 0])
    with pytest.raises(ValueError, match="parent"):
        w.add_belt(make(parent=s))


def test_belt_ids_are_separate_from_body_ids():
    w, _ = sun_world()
    assert w.add_belt(make()) == 0
    other = w.add(Body("P", "planet", 1e24, 1e6), [AU, 0, 0], [0, 0, 0])
    assert other == 1 and w.add_belt(make(name="b")) == 1
    w.remove_belt(0)
    assert w.add_belt(make(name="c")) == 2
    assert w.copy()._next_belt_id == 3


@pytest.mark.parametrize("pair", [False, True])
def test_parent_removed_drops_belt_with_notice(pair):
    w, sun = sun_world()
    other = w.add(Body("Twin", "star", M_SUN, 7e8), [1e10, 0, 0], [0, 0, 0])
    keep = w.add(Body("Far", "star", M_SUN, 7e8), [1e13, 0, 0], [0, 0, 0])
    w.add_belt(make(parent=(sun, other) if pair else sun))
    w.add_belt(make(name="Safe", parent=keep))
    sim = Simulation(w)
    w.remove(other if pair else sun)
    assert [b.name for b in w.belts] == ["Safe"]
    drain_notices(sim)
    gone = "Twin" if pair else "Sun"
    assert sim.events == [Notice(w.time, f"Main: removed with {gone}")]
    assert w.pending_notices == []


def test_parent_absorbed_reparents_and_is_continuous():
    w = World()
    big = w.add(Body("Big", "planet", 3e24, 1e4), [0, 0, 0], [0, 0, 0])
    small = w.add(Body("Small", "planet", 1e24, 1e4), [1.5e4, 0, 0], [0, 0, 0])
    belt = make(parent=small, inner=1e11, outer=2e11)
    w.add_belt(belt)
    w.time = 5e5
    sim = Simulation(w)
    before = belt_positions(w, belt)
    old_mu = belt.mu
    sim.step(0.0)  # collision resolves; time does not advance
    assert len(w) == 1 and belt.parent == big
    assert belt.mu == pytest.approx(w.mu[0]) and belt.mu != old_mu
    after = belt_positions(w, belt)
    assert np.abs(after - before).max() < 1e-6 * belt.inner


def test_pair_belt_collapses_to_single_parent_when_pair_merges():
    w = World()
    a = w.add(Body("A", "planet", 3e24, 1e4), [0, 0, 0], [0, 0, 0])
    b = w.add(Body("B", "planet", 1e24, 1e4), [1.5e4, 0, 0], [0, 0, 0])
    belt = make(parent=(a, b), inner=1e10, outer=2e10)
    w.add_belt(belt)
    Simulation(w).step(0.0)
    assert belt.parent == a and len(w.belts) == 1


def test_sync_belt_mu_keeps_positions_continuous():
    w, sun = sun_world()
    w.time = 3e6
    belt = make()
    w.add_belt(belt)
    before = belt_positions(w, belt)
    w.set_mass(sun, 2 * M_SUN)
    sync_belt_mu(w)
    assert belt.mu == pytest.approx(w.mu[0])
    np.testing.assert_allclose(belt_positions(w, belt), before, atol=1e-3)
    w.time += 1e6  # and from there rocks move at the new rate
    assert np.abs(belt_positions(w, belt) - before).max() > 1e6


def test_copy_carries_belts_and_drop_belts():
    w, sun = sun_world()
    belt = make()
    w.add_belt(belt)
    w.time = 1e6
    w.set_mass(sun, 2 * M_SUN)
    sync_belt_mu(w)
    c = w.copy()
    assert len(c.belts) == 1 and c.belts[0] is not belt
    np.testing.assert_array_equal(belt_positions(c, c.belts[0]), belt_positions(w, belt))
    c.belts[0].name = "changed"
    assert belt.name == "Main"
    assert w.copy(drop_belts=True).belts == []
    extra = w.add(Body("X", "planet", 1e24, 1e6), [AU, 0, 0], [0, 0, 0])
    assert len(w.copy(drop=[extra]).belts) == 1
    assert w.copy(drop=[sun]).belts == []


def test_belt_positions_20k_shape_and_rocks_generated_once(monkeypatch):
    w, _ = sun_world()
    belt = make(count=MAX_BELT_COUNT)
    w.add_belt(belt)
    w.time = 1e7
    assert belt_positions(w, belt).shape == (MAX_BELT_COUNT, 3)

    def no_rng(*_args, **_kwargs):
        raise AssertionError("rocks regenerated")

    monkeypatch.setattr(np.random, "default_rng", no_rng)
    w.time += 3600.0  # a new time recomputes positions but reuses the rocks
    assert belt_positions(w, belt).shape == (MAX_BELT_COUNT, 3)


def test_belt_positions_reused_while_nothing_changes():
    w, sun = sun_world()
    belt = make()
    w.add_belt(belt)
    first = belt_positions(w, belt)
    assert belt_positions(w, belt) is first  # paused: same time, same parent, nothing recomputed
    assert not first.flags.writeable  # the shared result cannot be scribbled on
    w.time += 1.0
    moved = belt_positions(w, belt)
    assert moved is not first
    w.pos[0] += [1e9, 0, 0]
    assert belt_positions(w, belt) is not moved  # the parent moved
    w.set_mass(sun, 2 * M_SUN)
    sync_belt_mu(w)
    again = belt_positions(w, belt)
    assert belt_positions(w, belt) is again
    clone = belt.clone()
    assert clone._positions is None  # a clone never sees its original's last result


@pytest.mark.perf
def test_belt_positions_20k_under_10ms():
    w, _ = sun_world()
    belt = make(count=MAX_BELT_COUNT)
    w.add_belt(belt)
    w.time = 1e7
    belt_positions(w, belt)  # warm the element cache
    best = math.inf
    for _ in range(15):
        w.time += 1.0  # a moving clock, so each call does the full solve
        t0 = time.perf_counter()
        belt_positions(w, belt)
        best = min(best, time.perf_counter() - t0)
    print(f"belt_positions 20k rocks: {best * 1e3:.2f} ms (best of 15)")
    assert best < 0.010
