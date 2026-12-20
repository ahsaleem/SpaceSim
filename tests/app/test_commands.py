from pathlib import Path

import numpy as np
import pytest

from spacesim.app import commands
from spacesim.app.state import AppState
from spacesim.core.bodies import Body
from spacesim.core.hierarchy import circumbinary_pair, find_primary, osculating_elements
from spacesim.core.kepler import OrbitalElements
from spacesim.core.scenario import load_scenario
from spacesim.core.units import AU, G
from spacesim.render.camera import OrbitCamera
from spacesim.render.renderer import RenderOptions
from spacesim.render.trails import Trails


@pytest.fixture
def state():
    sc = load_scenario("scenarios/earth_moon.toml")
    s = AppState(sc, Path("scenarios/earth_moon.toml"), OrbitCamera(), RenderOptions(), Trails())
    commands.focus(s, sc.simulation.world.find("Earth").id)
    return s


def w(s):
    return s.scenario.simulation.world


def test_focus_sets_min_distance(state):
    assert state.camera.min_distance == pytest.approx(1.05 * 6.371e6)


def test_removing_focused_and_selected_body_retargets_parent(state):  # Review Focus 1
    moon = w(state).find("Moon").id
    commands.focus(state, moon)
    commands.select(state, moon)
    commands.remove_body(state, moon)
    commands.sync_after_world_change(state)
    assert state.selected_id is None and state.camera.target_id == w(state).find("Earth").id


def test_absorbed_target_follows_absorber(state):  # Review Focus 1
    iss = w(state).find("ISS")
    earth = w(state).find("Earth")
    commands.focus(state, iss.id)
    i = w(state).index_of(iss.id)
    w(state).pos[i] = w(state).pos[w(state).index_of(earth.id)] + [1e6, 0, 0]  # inside Earth
    state.scenario.simulation.step(1.0)
    commands.sync_after_world_change(state)
    assert state.camera.target_id == earth.id and "ISS" in state.status


def test_warp_steps_clamp(state):
    for _ in range(20):
        commands.warp_up(state)
    assert state.scenario.simulation.time_warp == 1e7
    for _ in range(20):
        commands.warp_down(state)
    assert state.scenario.simulation.time_warp == 0.1


def test_warp_moves_to_nearest_step_from_off_step_value(state):
    state.scenario.simulation.time_warp = 50.0
    commands.warp_up(state)
    assert state.scenario.simulation.time_warp == 100
    state.scenario.simulation.time_warp = 50.0
    commands.warp_down(state)
    assert state.scenario.simulation.time_warp == 10


def test_focus_resets_distance_only_when_out_of_range(state):
    moon = w(state).find("Moon")
    state.camera.distance = 1e7  # inside [1.05 r, 1000 r] for the Moon
    commands.focus(state, moon.id)
    assert state.camera.distance == 1e7
    state.camera.distance = 1e13
    commands.focus(state, moon.id)
    assert state.camera.distance == pytest.approx(4 * moon.radius)


def test_focus_default_picks_first_star_or_planet(state):
    state.camera.target_id = None
    commands.focus_default(state)
    assert state.camera.target_id == w(state).find("Earth").id


def test_sync_reports_last_of_several_new_events(state):
    world = w(state)
    earth = world.find("Earth")
    for name in ("ISS", "Moon"):
        world.pos[world.index_of(world.find(name).id)] = world.pos[
            world.index_of(earth.id)
        ] + [1e6, 0, 0]
    world.invalidate()
    state.scenario.simulation.step(1.0)
    events = state.scenario.simulation.events
    assert len(events) == 2
    commands.sync_after_world_change(state)
    last = events[-1]
    assert state.status == f"{last.absorbed_name} collided with {last.absorber_name}"
    assert state.seen_events == 2


def test_remove_body_clears_selection_and_forgets_trail(state):
    moon = w(state).find("Moon").id
    state.trails.record(w(state))
    commands.select(state, moon)
    commands.remove_body(state, moon)
    assert state.selected_id is None
    assert len(state.trails.points(moon)) == 0
    assert w(state).find("Moon") is None
    assert "Moon" in state.status


def _drawn(s, ids):
    """A renderer-style last_draw: centres relative to the camera target, true radii."""
    world = w(s)
    origin = world.pos[world.index_of(s.camera.target_id)]
    return {
        i: (world.pos[world.index_of(i)] - origin, world.get(i).radius)
        for i in ids
    }


def test_pick_centre_hits_focused_body_and_empty_corner_misses(state):
    earth = w(state).find("Earth").id
    drawn = _drawn(state, [b.id for b in w(state).bodies])
    assert commands.pick_body(state, drawn, 400, 300, 800, 600) == earth
    assert commands.pick_body(state, drawn, 2, 2, 800, 600) is None
    assert commands.pick_body(state, drawn, 400, 300, 0, 600) is None


def test_pick_off_centre_body_maps_row_back_to_id(state):
    moon = w(state).find("Moon").id
    commands.focus(state, w(state).find("Earth").id)
    state.camera.distance = 1e9  # Earth and Moon both in view
    drawn = _drawn(state, [b.id for b in w(state).bodies])
    labels = {name: (x, y) for name, x, y in commands.label_positions(state, drawn, 800, 600)}
    x, y = labels["Moon"]
    assert commands.pick_body(state, drawn, x, y, 800, 600) == moon


def test_labels_skip_bodies_behind_camera_and_empty_viewport(state):
    world = w(state)
    earth = world.find("Earth").id
    drawn = _drawn(state, [earth])
    behind = 2 * state.camera.eye_offset()
    drawn[world.find("Moon").id] = (behind, 1.0)
    names = [n for n, _, _ in commands.label_positions(state, drawn, 800, 600)]
    assert names == ["Earth"]
    assert commands.label_positions(state, drawn, 0, 0) == []


def test_labels_hide_tiny_bodies_in_a_crowd(state):
    from spacesim.core.bodies import Body

    world = w(state)
    earth_pos = world.pos[world.index_of(world.find("Earth").id)]
    for k in range(55):
        world.add(Body(f"debris{k}", "asteroid", 1.0, 1.0), earth_pos + [7e6 + k * 1e4, 0, 0], [0, 0, 0])
    drawn = _drawn(state, [b.id for b in world.bodies])
    names = [n for n, _, _ in commands.label_positions(state, drawn, 800, 600)]
    assert "Earth" in names and not any(n.startswith("debris") for n in names)
    few = {i: drawn[i] for i in list(drawn)[-10:]}
    assert len(commands.label_positions(state, few, 800, 600)) == 10


def test_add_body_around_moon(state):
    moon = w(state).find("Moon").id
    bid = commands.add_body(
        state,
        Body("Probe", "satellite", 10.0, 1.0, parent_id=moon),
        moon,
        OrbitalElements.from_a(2.5e6, 0.0),
    )
    d = w(state).pos[w(state).index_of(bid)] - w(state).pos[w(state).index_of(moon)]
    assert np.linalg.norm(d) == pytest.approx(2.5e6) and state.selected_id == bid
    assert w(state).get(bid).parent_id == moon


def test_apply_elements_replaces_orbit(state):
    iss = w(state).find("ISS").id
    earth = w(state).find("Earth").id
    commands.apply_elements(state, iss, OrbitalElements.from_a(1.0e7, 0.0))
    d = w(state).pos[w(state).index_of(iss)] - w(state).pos[w(state).index_of(earth)]
    assert np.linalg.norm(d) == pytest.approx(1.0e7)


def test_apply_elements_without_parent_raises(state):
    earth = w(state).find("Earth").id
    with pytest.raises(ValueError):
        commands.apply_elements(state, earth, OrbitalElements.from_a(1.0e7, 0.0))


def test_open_broken_scenario_keeps_current(state, tmp_path):
    bad = tmp_path / "bad.toml"
    bad.write_text('name = "x"\n[[body]]\nname = "A"\n')
    before = state.scenario
    assert commands.open_scenario(state, bad) is False
    assert state.scenario is before and "bad.toml" in state.status


def test_open_missing_file_keeps_current(state, tmp_path):
    before = state.scenario
    assert commands.open_scenario(state, tmp_path / "nope.toml") is False
    assert state.scenario is before and "nope.toml" in state.status


def test_save_then_open_round_trip(state, tmp_path):
    p = tmp_path / "s.toml"
    commands.save_scenario_as(state, p)
    assert state.scenario_path == p and "s.toml" in state.status
    assert commands.open_scenario(state, p) is True and w(state).find("Lunar Orbiter") is not None


def test_open_resets_session_state_and_keeps_warp(state, tmp_path):
    p = tmp_path / "s.toml"
    commands.save_scenario_as(state, p)
    old_trails = state.trails
    state.scenario.simulation.time_warp = 1e5
    state.selected_id = w(state).find("Moon").id
    state.seen_events = 3
    assert commands.open_scenario(state, p) is True
    assert state.trails is not old_trails
    assert state.selected_id is None and state.seen_events == 0
    assert state.scenario.simulation.time_warp == 1e5
    assert state.camera.target_id == w(state).find("Earth").id


def test_add_then_save_then_open_keeps_new_satellite(state, tmp_path):
    moon = w(state).find("Moon").id
    commands.add_body(
        state,
        Body("Probe", "satellite", 10.0, 1.0),
        moon,
        OrbitalElements.from_a(2.5e6, 0.1, 0.3),
    )
    p = tmp_path / "s.toml"
    commands.save_scenario_as(state, p)
    assert commands.open_scenario(state, p) is True
    probe = w(state).find("Probe")
    assert probe is not None and w(state).get(probe.parent_id).name == "Moon"


def test_toggle_pause(state):
    commands.toggle_pause(state)
    assert state.scenario.simulation.paused is True
    commands.toggle_pause(state)
    assert state.scenario.simulation.paused is False


def test_parent_elements_use_parent_frame_not_primary(state):
    # parent_id (Moon) differs from the SOI primary (Earth); Apply must keep the position
    # relative to parent_id when the elements come from parent_elements.
    wd = w(state)
    sat = wd.find("ISS")
    moon = wd.find("Moon").id
    assert find_primary(wd, sat.id) != moon
    sat.parent_id = moon
    i, j = wd.index_of(sat.id), wd.index_of(moon)
    before = wd.pos[i] - wd.pos[j]
    el = commands.parent_elements(state, sat.id)
    commands.apply_elements(state, sat.id, el)
    after = wd.pos[wd.index_of(sat.id)] - wd.pos[wd.index_of(moon)]
    assert after == pytest.approx(before, rel=1e-6, abs=1e-3)


def test_light_parent_is_rejected(state):
    iss = w(state).find("ISS").id
    probe = Body("Probe", "satellite", 10.0, 1.0)
    with pytest.raises(ValueError, match="too light to orbit"):
        commands.add_body(state, probe, iss, OrbitalElements.from_a(1e5, 0.0))
    other = w(state).find("GPS-1").id
    w(state).get(other).parent_id = iss
    with pytest.raises(ValueError, match="too light to orbit"):
        commands.apply_elements(state, other, OrbitalElements.from_a(1e5, 0.0))


def test_open_binary_file_keeps_current_world(state, tmp_path):
    bad = tmp_path / "pic.jpg"
    bad.write_bytes(b"\xff\xd8\xff\xe0\x00\x10JFIF\x80\x81")
    before = state.scenario
    assert commands.open_scenario(state, bad) is False
    assert state.scenario is before and "pic.jpg" in state.status


def test_pick_ignores_ids_no_longer_in_the_world(state):
    drawn = _drawn(state, [b.id for b in w(state).bodies])
    earth = w(state).find("Earth").id
    stale = {**drawn, 9999: (drawn[earth][0], drawn[earth][1] * 2)}  # bigger, same centre
    assert commands.pick_body(state, stale, 400, 300, 800, 600) == earth


# --- Task 8: Inspector edit flow ---------------------------------------------------------------


def _id(s, name):
    return w(s).find(name).id


def _rel(s, body_id, parent_id):
    world = w(s)
    i, j = world.index_of(body_id), world.index_of(parent_id)
    return np.concatenate([world.pos[i] - world.pos[j], world.vel[i] - world.vel[j]])


def test_apply_moves_moons_with_planet(state):
    moon, orbiter = _id(state, "Moon"), _id(state, "Lunar Orbiter")
    rel = _rel(state, orbiter, moon)
    before = w(state).pos[w(state).index_of(moon)].copy()
    commands.apply_elements(state, moon, OrbitalElements.from_a(5e8, 0.1))
    assert not np.allclose(w(state).pos[w(state).index_of(moon)], before)
    assert np.allclose(_rel(state, orbiter, moon), rel)


def test_apply_clears_trail(state):
    moon = _id(state, "Moon")
    state.trails.record(w(state))
    assert state.trails.points(moon).shape[0] > 0
    commands.apply_elements(state, moon, OrbitalElements.from_a(5e8, 0.1))
    assert state.trails.points(moon).shape[0] == 0


def test_begin_edit_creates_draft_and_ghost(state):
    moon = _id(state, "Moon")
    commands.begin_edit(state, moon)
    assert state.edit is not None and state.edit.body_id == moon
    assert state.ghost is not None and state.ghost.parent_id == _id(state, "Earth")
    commands.end_edit(state)
    assert state.edit is None and state.ghost is None


def test_begin_edit_refuses_a_parentless_body(state):
    commands.begin_edit(state, _id(state, "Earth"))
    assert state.edit is None


def test_edit_ends_when_body_absorbed(state):  # Review Focus 2
    commands.begin_edit(state, _id(state, "Moon"))
    w(state).remove(_id(state, "Moon"))
    commands.sync_after_world_change(state)
    assert state.edit is None and state.ghost is None


def test_edit_ends_when_selection_changes(state):
    commands.select(state, _id(state, "Moon"))
    commands.begin_edit(state, _id(state, "Moon"))
    commands.select(state, _id(state, "Earth"))
    assert state.edit is None and state.ghost is None


def test_set_appearance_marks_dirty(state):
    moon = _id(state, "Moon")
    state.dirty = False
    commands.set_appearance(
        state, moon, color=(0.1, 0.2, 0.3), texture="moon.jpg", rotation_period=1000.0, emits_light=True
    )
    body = w(state).get(moon)
    assert state.dirty and body.color == (0.1, 0.2, 0.3) and body.texture == "moon.jpg"
    assert body.rotation_period == 1000.0 and body.emits_light is True
    commands.set_appearance(state, moon, texture="")
    assert w(state).get(moon).texture is None and w(state).get(moon).color == (0.1, 0.2, 0.3)


def test_new_scenario_ends_the_edit(state):
    commands.begin_edit(state, _id(state, "Moon"))
    assert commands.open_scenario(state, Path("scenarios/solar_system.toml"))
    assert state.edit is None and state.ghost is None


def test_set_warp_index_clamps_out_of_range(state):
    sim = state.scenario.simulation
    commands.set_warp_index(state, 20)
    assert sim.time_warp == commands.WARP_STEPS[-1]
    commands.set_warp_index(state, -3)
    assert sim.time_warp == commands.WARP_STEPS[0]
    commands.set_warp_index(state, 3)
    assert sim.time_warp == commands.WARP_STEPS[3]


def test_event_text_uses_event_text():
    from spacesim.core.collisions import CollisionEvent
    from spacesim.core.events import Notice

    assert commands.event_text(CollisionEvent(1.0, 1, 2, "A", "B")) == "B collided with A"
    assert commands.event_text(Notice(2.0, "hello")) == "hello"


def _iss(state):
    return w(state).find("ISS")


def test_set_engine_validates(state):
    iss = _iss(state)
    mass = iss.mass
    for isp, prop in ((float("nan"), 10.0), (300.0, mass), (300.0, mass * 2), (300.0, -1.0), (0.0, 1.0)):
        with pytest.raises(ValueError):
            commands.set_engine(state, iss.id, isp, prop)
        assert iss.engine is None
    commands.set_engine(state, iss.id, 300.0, 100.0)
    assert iss.engine.isp == 300.0 and iss.engine.propellant == 100.0 and state.dirty
    with pytest.raises(ValueError):
        commands.set_engine(state, iss.id, 300.0, mass)
    assert iss.engine.propellant == 100.0


def test_burn_now_logs_event_and_marks_dirty(state):
    iss = _iss(state)
    commands.set_engine(state, iss.id, 300.0, 0.25 * iss.mass)
    state.dirty = False
    n = len(state.scenario.simulation.events)
    event = commands.burn_now(state, iss.id, 10.0, 0.0, 0.0)
    assert event.applied == pytest.approx(10.0)
    assert len(state.scenario.simulation.events) == n + 1
    assert state.scenario.simulation.events[-1] is event
    assert state.dirty
    with pytest.raises(ValueError):
        commands.burn_now(state, iss.id, float("nan"), 0.0, 0.0)


def test_add_node_sorted_and_dirty(state):
    from spacesim.core.maneuvers import NodeAt

    iss = _iss(state)
    commands.set_engine(state, iss.id, 300.0, 100.0)
    state.dirty = False
    commands.add_node(state, iss.id, NodeAt.IN, 600.0)
    i = commands.add_node(state, iss.id, NodeAt.IN, 60.0)
    assert i == 0 and state.dirty
    times = [m.time for m in iss.maneuvers]
    assert times == sorted(times) and len(times) == 2
    with pytest.raises(ValueError):
        commands.add_node(state, iss.id, NodeAt.IN, 0.0)
    assert len(iss.maneuvers) == 2


def test_set_node_dv_keeps_time(state):
    from spacesim.core.maneuvers import NodeAt

    iss = _iss(state)
    commands.set_engine(state, iss.id, 300.0, 100.0)
    commands.add_node(state, iss.id, NodeAt.IN, 60.0)
    t = iss.maneuvers[0].time
    commands.set_node_dv(state, iss.id, iss.maneuvers[0], 5.0, 1.0, -2.0)
    m = iss.maneuvers[0]
    assert (m.time, m.prograde, m.normal, m.radial) == (t, 5.0, 1.0, -2.0)
    with pytest.raises(ValueError):
        commands.set_node_dv(state, iss.id, iss.maneuvers[0], float("inf"), 0.0, 0.0)
    assert iss.maneuvers[0] == m
    commands.remove_node(state, iss.id, iss.maneuvers[0])
    assert iss.maneuvers == []


def test_remove_engine_clears_nodes(state):
    from spacesim.core.maneuvers import NodeAt

    iss = _iss(state)
    commands.set_engine(state, iss.id, 300.0, 100.0)
    commands.add_node(state, iss.id, NodeAt.IN, 60.0)
    commands.remove_engine(state, iss.id)
    assert iss.engine is None and iss.maneuvers == []


def test_engine_commands_reject_massive_bodies(state):
    moon = w(state).find("Moon").id
    with pytest.raises(ValueError):
        commands.set_engine(state, moon, 300.0, 1.0)
    with pytest.raises(ValueError):
        commands.burn_now(state, moon, 1.0, 0.0, 0.0)
    from spacesim.core.maneuvers import NodeAt

    with pytest.raises(ValueError):
        commands.add_node(state, moon, NodeAt.IN, 60.0)
    assert w(state).get(moon).engine is None


def test_reset_restores_propellant_and_nodes(state):
    from spacesim.app import session
    from spacesim.core.maneuvers import NodeAt

    iss = _iss(state)
    commands.set_engine(state, iss.id, 300.0, 100.0)
    commands.add_node(state, iss.id, NodeAt.IN, 600.0)
    state.take_snapshot()
    prop, nodes, mass = iss.engine.propellant, list(iss.maneuvers), iss.mass
    commands.burn_now(state, iss.id, 20.0, 0.0, 0.0)
    commands.add_node(state, iss.id, NodeAt.IN, 60.0)
    assert iss.engine.propellant < prop
    session.reset_to_start(state)
    iss = _iss(state)
    assert iss.engine.propellant == pytest.approx(prop)
    assert iss.mass == pytest.approx(mass)
    assert iss.maneuvers == nodes


def _engine_iss(state):
    iss = _iss(state)
    commands.set_engine(state, iss.id, 300.0, 100.0)
    return iss


def test_set_node_dv_on_vanished_node_raises(state):
    from spacesim.core.maneuvers import NodeAt
    from spacesim.core.propulsion import Maneuver

    iss = _engine_iss(state)
    commands.add_node(state, iss.id, NodeAt.IN, 60.0)
    stranger = Maneuver(60.0)  # equal to nothing in the list by identity
    with pytest.raises(ValueError, match="no longer exists"):
        commands.set_node_dv(state, iss.id, stranger, 1.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="no longer exists"):
        commands.remove_node(state, iss.id, stranger)
    assert len(iss.maneuvers) == 1


def test_remove_node_by_identity(state):
    from spacesim.core.maneuvers import NodeAt

    iss = _engine_iss(state)
    commands.add_node(state, iss.id, NodeAt.IN, 60.0)
    commands.add_node(state, iss.id, NodeAt.IN, 60.0)  # equal time, distinct objects
    first, second = iss.maneuvers
    commands.remove_node(state, iss.id, second)
    assert len(iss.maneuvers) == 1 and iss.maneuvers[0] is first
    with pytest.raises(ValueError, match="no longer exists"):
        commands.remove_node(state, iss.id, second)


def test_set_node_dv_targets_same_node_after_insert(state):
    from spacesim.core.maneuvers import NodeAt

    iss = _engine_iss(state)
    commands.add_node(state, iss.id, NodeAt.IN, 600.0)
    a = iss.maneuvers[0]
    commands.add_node(state, iss.id, NodeAt.IN, 60.0)
    b = iss.maneuvers[0]
    assert b is not a
    commands.set_node_dv(state, iss.id, a, 7.0, 0.0, 0.0)
    assert iss.maneuvers[0] is b and b.prograde == 0.0
    assert iss.maneuvers[1].prograde == 7.0 and iss.maneuvers[1].time == a.time


def test_burn_now_rejects_huge_delta_v(state):
    iss = _iss(state)
    commands.set_engine(state, iss.id, 300.0, 100.0)
    with pytest.raises(ValueError, match="10,000 km/s"):
        commands.burn_now(state, iss.id, 1e200, 0.0, 0.0)


def test_node_dv_rejects_huge_delta_v(state):
    from spacesim.core.maneuvers import NodeAt

    iss = _iss(state)
    commands.set_engine(state, iss.id, 300.0, 100.0)
    commands.add_node(state, iss.id, NodeAt.IN, 600.0)
    with pytest.raises(ValueError, match="10,000 km/s"):
        commands.set_node_dv(state, iss.id, iss.maneuvers[0], 1e200, 0.0, 0.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"drag": float("nan")},
        {"drag": -1.0},
        {"drag": 101.0},
        {"j2": -1.0},
        {"j2": float("inf")},
    ],
)
def test_set_physics_rejects_bad_values_without_change(state, kwargs):
    earth = w(state).find("Earth")
    before = (earth.j2, earth.atmosphere, earth.drag)
    state.dirty = False
    with pytest.raises(ValueError):
        commands.set_physics(state, earth.id, **kwargs)
    assert (earth.j2, earth.atmosphere, earth.drag) == before
    assert not state.dirty


def test_set_physics_valid_marks_dirty_and_invalidates(state):
    earth = w(state).find("Earth")
    _ = w(state).j2  # warm the cache
    state.dirty = False
    commands.set_physics(state, earth.id, j2=2e-3, atmosphere=False, drag=5.0)
    assert (earth.j2, earth.atmosphere, earth.drag) == (2e-3, False, 5.0)
    assert state.dirty
    assert w(state).j2[w(state).index_of(earth.id)] == 2e-3


# -- circumbinary orbits (Tatooine in the binary-star scenario) ---------------------------------


@pytest.fixture
def binary():
    path = Path("scenarios/binary_star.toml")
    return AppState(load_scenario(path), path, OrbitCamera(), RenderOptions(), Trails())


def test_circumbinary_planet_is_edited_about_the_pair(binary):
    wd = w(binary)
    tat = wd.find("Tatooine")
    a, b = wd.find("Star A"), wd.find("Star B")
    el = commands.parent_elements(binary, tat.id)
    readout = osculating_elements(wd, tat.id)[1]
    assert not el.is_open and el.e < 1e-6  # circular about the barycentre, not e = 8 about Star A
    assert el.a == pytest.approx(readout.a, rel=1e-12) and el.e == pytest.approx(readout.e, abs=1e-12)
    assert commands.edit_frame_name(binary, tat.id) == "Star A + Star B"
    commands.begin_edit(binary, tat.id)
    draft = binary.edit
    assert draft is not None and draft.partner_id == b.id and draft.parent_id == a.id
    assert draft.mu == pytest.approx(G * (a.mass + b.mass + tat.mass), rel=1e-12)
    separation = np.linalg.norm(wd.pos[wd.index_of(a.id)] - wd.pos[wd.index_of(b.id)])
    b_reach = separation * a.mass / (a.mass + b.mass) + b.radius  # Star B's path, from the barycentre
    assert draft.parent_radius == pytest.approx(b_reach, rel=1e-9) and draft.parent_radius < draft.a
    assert binary.ghost.parent_id == a.id and binary.ghost.partner_id == b.id


def test_circumbinary_edit_round_trips_and_stays_bound(binary):
    wd = w(binary)
    tat = wd.find("Tatooine")
    commands.begin_edit(binary, tat.id)
    draft = binary.edit
    assert draft.a == pytest.approx(1.5 * AU, rel=1e-6)
    draft.set_field_text("a", "2 AU")
    commands.apply_elements(binary, tat.id, draft.elements())
    commands.end_edit(binary)
    el = commands.parent_elements(binary, tat.id)
    assert el.a == pytest.approx(2 * AU, rel=1e-9) and el.e < 1e-6
    _primary, readout = osculating_elements(wd, tat.id)
    assert circumbinary_pair(wd, tat.id) == (wd.find("Star A").id, wd.find("Star B").id)
    assert readout.a == pytest.approx(2 * AU, rel=1e-9)
    sim = binary.scenario.simulation
    for _ in range(200):  # ~ a third of the new orbit: still bound to the pair, still near-circular
        sim.step(86400.0)
    _primary, later = osculating_elements(wd, tat.id)
    assert circumbinary_pair(wd, tat.id) is not None
    assert not later.is_open and later.e < 0.05
    assert later.a == pytest.approx(2 * AU, rel=0.05)


def test_plain_planet_still_edited_about_its_parent(state):
    wd = w(state)
    moon = wd.find("Moon")
    commands.begin_edit(state, moon.id)
    assert state.edit.partner_id is None and state.ghost.partner_id is None
    assert commands.edit_frame_name(state, moon.id) == "Earth"


def test_circumbinary_edit_ends_when_the_partner_star_goes(binary):
    tat = w(binary).find("Tatooine")
    commands.begin_edit(binary, tat.id)
    w(binary).remove(w(binary).find("Star B").id)
    commands.sync_after_world_change(binary)
    assert binary.edit is None and binary.ghost is None
