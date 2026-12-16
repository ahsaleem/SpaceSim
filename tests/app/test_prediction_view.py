import math
import time
from pathlib import Path

import numpy as np
import pytest

from spacesim.app import commands
from spacesim.app.prediction_view import (
    PREDICTION_REFRESH,
    PREDICTION_SLICE,
    displayed_path,
    prediction_markers,
    update_prediction,
)
from spacesim.app.state import AppState
from spacesim.core.prediction import Marker, MarkerKind
from spacesim.core.propulsion import Engine, Maneuver
from spacesim.core.scenario import load_scenario
from spacesim.core.units import M_EARTH, G
from spacesim.render.camera import OrbitCamera
from spacesim.render.renderer import RenderOptions
from spacesim.render.trails import Trails


@pytest.fixture
def state():
    sc = load_scenario("scenarios/earth_moon.toml")
    s = AppState(sc, Path("scenarios/earth_moon.toml"), OrbitCamera(), RenderOptions(), Trails())
    commands.focus(s, sc.simulation.world.find("Earth").id)
    return s


def world(s):
    return s.scenario.simulation.world


def iss(s):
    return world(s).find("ISS")


def arm(s, nodes=()):
    """Select the ISS and give it an engine (and nodes)."""
    craft = iss(s)
    craft.engine = Engine(300.0, 1000.0)
    for m in nodes:
        commands_schedule(craft, m)
    commands.select(s, craft.id)
    return craft


def commands_schedule(craft, m):
    from spacesim.core.maneuvers import schedule

    schedule(craft, m)


def finish(s):
    for _ in range(2000):
        update_prediction(s, 0.0, slice_s=1.0)
        if s.prediction.path.done:
            return s.prediction.path
    raise AssertionError("never finished")


def test_no_prediction_without_engine_or_plan(state):
    commands.select(state, iss(state).id)
    update_prediction(state, 0.0)
    assert state.prediction is None  # no engine
    iss(state).engine = Engine(300.0, 1000.0)
    update_prediction(state, 0.0)
    assert state.prediction is None  # engine, but no nodes and no draft
    commands.select(state, world(state).find("Moon").id)
    update_prediction(state, 0.0)
    assert state.prediction is None


def test_prediction_starts_for_selected_craft_with_node(state):
    craft = arm(state, [Maneuver(world(state).time + 600.0, prograde=50.0)])
    update_prediction(state, 1.0)
    assert state.prediction is not None and state.prediction.path.craft_id == craft.id
    assert state.prediction_started == 1.0
    assert state.prediction_key is not None


def test_draft_burn_starts_prediction(state):
    arm(state)
    state.burn_draft = (100.0, 0.0, 0.0)
    path = finish(state)
    assert [m.kind for m in path.markers].count(MarkerKind.NODE) == 1
    assert len(path.burns) == 1


def test_invalid_draft_clears_prediction_instead_of_raising(state):
    arm(state)
    state.burn_draft = (100.0, 0.0, 0.0)
    update_prediction(state, 0.0)
    assert state.prediction is not None
    state.burn_draft = (math.nan, 0.0, 0.0)
    update_prediction(state, 0.0)
    assert state.prediction is None and state.prediction_key is None
    state.burn_draft = (math.inf, 0.0, 0.0)
    update_prediction(state, 0.0)
    assert state.prediction is None


def test_prediction_restarts_when_nodes_change(state):
    craft = arm(state, [Maneuver(world(state).time + 600.0, prograde=50.0)])
    update_prediction(state, 0.0)
    first = state.prediction
    update_prediction(state, 0.0)
    assert state.prediction is first  # same plan: keeps going
    commands_schedule(craft, Maneuver(world(state).time + 900.0, prograde=5.0))
    update_prediction(state, 0.0)
    assert state.prediction is not first


def test_finished_prediction_refreshes_only_after_time_moves(state):
    arm(state, [Maneuver(world(state).time + 600.0, prograde=50.0)])
    finish(state)
    done = state.prediction
    update_prediction(state, PREDICTION_REFRESH + 1.0)
    assert state.prediction is done  # world time has not moved
    world(state).time += 10.0
    update_prediction(state, 1.0)
    assert state.prediction is done  # too soon
    update_prediction(state, PREDICTION_REFRESH + 1.0)
    assert state.prediction is not done


def test_prediction_dropped_when_craft_removed(state):
    craft = arm(state, [Maneuver(world(state).time + 600.0, prograde=50.0)])
    update_prediction(state, 0.0)
    commands.remove_body(state, craft.id)
    commands.sync_after_world_change(state)
    update_prediction(state, 0.0)
    assert state.prediction is None


def test_prediction_dropped_when_selection_changes(state):
    arm(state, [Maneuver(world(state).time + 600.0, prograde=50.0)])
    update_prediction(state, 0.0)
    commands.select(state, world(state).find("Moon").id)
    update_prediction(state, 0.0)
    assert state.prediction is None


def test_update_prediction_respects_slice(state, fake_clock):
    arm(state, [Maneuver(world(state).time + 600.0, prograde=50.0)])
    clock = fake_clock(0.001)
    for _ in range(2):  # the first call also constructs the predictor
        before = clock.now
        update_prediction(state, 0.0)
        assert state.prediction is not None
        assert clock.now - before <= 3 * PREDICTION_SLICE  # reads stop once the slice is spent
    assert 1 < len(state.prediction.path.times) <= 12  # a few steps, not a run to completion


def centred_on_craft_reference(s):
    """Frame the camera on Earth, looking at the plane from afar."""
    commands.focus(s, world(s).find("Earth").id)
    s.camera.distance = 3e7


def test_markers_have_expected_labels(state):
    craft = arm(state, [Maneuver(world(state).time + 600.0, prograde=900.0)])
    path = finish(state)
    centred_on_craft_reference(state)
    labels = [t for t, _, _ in prediction_markers(state, 800, 600)]
    assert any(t.startswith("Node 1  T-00:10:00") for t in labels), labels
    assert any(t.startswith("Pe ") for t in labels), labels
    assert any(t.startswith("Ap ") for t in labels), labels
    assert craft.id == path.craft_id


def test_markers_for_a_hand_built_path_cover_every_kind(state):
    arm(state, [Maneuver(world(state).time + 600.0, prograde=50.0)])
    update_prediction(state, 0.0)
    path = state.prediction.path
    path.markers.clear()
    r = 7.0e6
    for kind, name, dist in (
        (MarkerKind.NODE, "", r),
        (MarkerKind.PERIAPSIS, "", 7.0e6),
        (MarkerKind.APOAPSIS, "", 1.4e7),
        (MarkerKind.ENCOUNTER, "Moon", r),
        (MarkerKind.IMPACT, "Mars", r),
    ):
        path.markers.append(Marker(kind, world(state).time + 3600.0, np.array([dist, 0.0, 0.0]), name))
    state.camera.distance = 5e7
    labels = {t.split(" ")[0]: t for t, _, _ in prediction_markers(state, 800, 600)}
    assert labels["Node"] == "Node 1  T-01:00:00"
    assert labels["Pe"] == "Pe 629 km"  # 7000 km - 6371 km
    assert labels["Ap"] == "Ap 7,629 km"
    assert labels["Moon"] == "Moon encounter in 01:00:00"
    assert labels["Impact"] == "Impact with Mars in 01:00:00"


def test_circular_orbit_has_no_apsis_labels(state):
    arm(state, [Maneuver(world(state).time + 600.0, prograde=0.0)])
    update_prediction(state, 0.0)
    path = state.prediction.path
    path.markers.clear()
    t = world(state).time
    r = 6.778e6
    path.markers.append(Marker(MarkerKind.PERIAPSIS, t + 100.0, np.array([r, 0.0, 0.0])))
    path.markers.append(Marker(MarkerKind.APOAPSIS, t + 200.0, np.array([r * 1.0002, 0.0, 0.0])))
    state.camera.distance = 5e7
    labels = [t for t, _, _ in prediction_markers(state, 800, 600)]
    assert not any(t.startswith(("Pe ", "Ap ")) for t in labels)


def test_markers_empty_when_reference_body_is_gone(state):
    arm(state, [Maneuver(world(state).time + 600.0, prograde=900.0)])
    finish(state)
    state.prediction.path.reference_id = 10**9
    assert prediction_markers(state, 800, 600) == []


def test_markers_empty_without_prediction(state):
    assert prediction_markers(state, 800, 600) == []




def test_prediction_restarts_after_reset(state):
    from spacesim.app import session

    state.take_snapshot()
    arm(state, [Maneuver(world(state).time + 600.0, prograde=50.0)])
    state.take_snapshot()
    commands.select(state, iss(state).id)
    update_prediction(state, 0.0)
    first = state.prediction
    session.reset_to_start(state)
    commands.select(state, iss(state).id)
    update_prediction(state, 0.0)
    assert state.prediction is not first and state.prediction is not None


def test_prediction_restarts_after_hand_edit(state):
    craft = arm(state, [Maneuver(world(state).time + 600.0, prograde=50.0)])
    update_prediction(state, 0.0)
    first = state.prediction
    world(state).shift_family(craft.id, np.array([1000.0, 0.0, 0.0]), np.zeros(3))
    update_prediction(state, 0.0)
    assert state.prediction is not first and state.prediction is not None


def test_primary_removed_while_nodes_pending(state):
    craft = arm(state, [Maneuver(world(state).time + 600.0, prograde=50.0)])
    update_prediction(state, 0.0)
    old_ref = state.prediction.path.reference_id
    world(state).remove(old_ref)
    state.camera.target_id = None
    assert prediction_markers(state, 800, 600) == []  # the old path has no reference now
    update_prediction(state, 0.0)  # must not raise
    p = state.prediction
    assert p is None or p.path.reference_id != old_ref
    assert craft.id in {b.id for b in world(state).bodies}


def test_update_prediction_slice_with_1000_satellites(state, fake_clock):
    from spacesim.core.bodies import Body

    w = world(state)
    earth = w.find("Earth")
    rng = np.random.default_rng(1)
    for k in range(1000):
        r = rng.uniform(7.0e6, 4.0e7)
        w.add(Body(f"S{k}", "satellite", 100.0, 1.0, parent_id=earth.id), [r, 0, 0],
              [0, math.sqrt(G * M_EARTH / r), 0])
    arm(state, [Maneuver(w.time + 600.0, prograde=50.0)])
    clock = fake_clock(0.001)
    for _ in range(2):
        before = clock.now
        update_prediction(state, 0.0)
        assert state.prediction is not None
        assert clock.now - before <= 3 * PREDICTION_SLICE  # reads stop once the slice is spent
    assert not state.prediction.path.done and 1 < len(state.prediction.path.times) <= 12


def test_update_prediction_slice_real_clock_sanity(state):
    from spacesim.core.bodies import Body

    w = world(state)
    earth = w.find("Earth")
    for k in range(1000):
        r = 7.0e6 + 3e4 * k
        w.add(Body(f"S{k}", "satellite", 100.0, 1.0, parent_id=earth.id), [r, 0, 0],
              [0, math.sqrt(G * M_EARTH / r), 0])
    arm(state, [Maneuver(w.time + 600.0, prograde=50.0)])
    started = time.perf_counter()
    update_prediction(state, 0.0)
    assert time.perf_counter() - started < 0.1  # coarse: 25x the slice


def test_refresh_keeps_old_path_until_new_done(state):
    arm(state, [Maneuver(world(state).time + 600.0, prograde=50.0)])
    old = finish(state)
    assert displayed_path(state) is old
    world(state).time += 10.0
    update_prediction(state, PREDICTION_REFRESH + 1.0, slice_s=1e-9)
    assert not state.prediction.path.done
    assert displayed_path(state) is old  # keeps the finished path meanwhile
    for _ in range(2000):
        update_prediction(state, PREDICTION_REFRESH + 1.0, slice_s=1.0)
        if state.prediction.path.done:
            break
    assert state.prediction.path.done
    assert displayed_path(state) is state.prediction.path and displayed_path(state) is not old


def test_key_change_drops_old_path_immediately(state):
    arm(state, [Maneuver(world(state).time + 600.0, prograde=50.0)])
    old = finish(state)
    state.burn_draft = (10.0, 0.0, 0.0)
    update_prediction(state, 0.0, slice_s=1e-9)
    shown = displayed_path(state)
    assert shown is not old and shown is state.prediction.path
    assert not shown.done


def test_burn_draft_resets_when_selection_changes(state):
    arm(state)
    update_prediction(state, 0.0)
    state.burn_draft = (5.0, 0.0, 0.0)
    update_prediction(state, 0.0)
    assert state.burn_draft == (5.0, 0.0, 0.0)  # same craft, same scenario: kept
    commands.select(state, world(state).find("Moon").id)
    update_prediction(state, 0.0)
    assert state.burn_draft == (0.0, 0.0, 0.0)


def test_burn_draft_resets_when_scenario_replaced(state):
    arm(state)
    update_prediction(state, 0.0)
    state.burn_draft = (5.0, 0.0, 0.0)
    state.scenario = load_scenario("scenarios/earth_moon.toml")
    update_prediction(state, 0.0)
    assert state.burn_draft == (0.0, 0.0, 0.0)


def test_burn_draft_resets_after_successful_burn_now(state, imgui_frames, monkeypatch):
    from imgui_bundle import imgui

    from spacesim.app import engine_panel

    craft = arm(state)
    state.burn_draft = (5.0, 0.0, 0.0)
    monkeypatch.setattr(imgui, "button", lambda label, *a, **k: label == "Burn now")
    imgui_frames.run(lambda: engine_panel.engine_section(state, craft), frames=1)
    assert state.burn_draft == (0.0, 0.0, 0.0)
    assert any(getattr(e, "applied", None) == 5.0 for e in state.scenario.simulation.events)


def test_leo_to_geo_transfer_orbit_is_labelled(state):
    from spacesim.core.scenario import load_scenario as load

    sc = load("scenarios/leo_to_geo.toml")
    s = AppState(sc, Path("scenarios/leo_to_geo.toml"), OrbitCamera(), RenderOptions(), Trails())
    craft = sc.simulation.world.find("Transfer Stage")
    commands.select(s, craft.id)
    finish(s)
    s.camera.target_id = sc.simulation.world.find("Earth").id
    s.camera.distance = 2e8
    labels = [t for t, _, _ in prediction_markers(s, 800, 600)]
    assert any(t.startswith("Pe ") for t in labels), labels
    assert any(t.startswith("Ap ") for t in labels), labels


def test_radial_burn_on_circular_orbit_shows_no_apsis_label_at_the_node():
    from spacesim.app.prediction_view import _marker_text
    from spacesim.core.prediction import Predictor
    from spacesim.core.simulation import Simulation
    from spacesim.core.units import R_EARTH
    from tests.core.test_prediction import earth_and_craft, run_to_done

    w, _, craft = earth_and_craft(nodes=[Maneuver(600.0, radial=300.0)])
    path = run_to_done(Predictor(Simulation(w), craft))
    nodes = [m for m in path.markers if m.kind is MarkerKind.NODE]
    texts = [_marker_text(path, m, nodes, R_EARTH, 0.0) for m in path.markers if m.time == 600.0]
    assert [t for t in texts if t and t.startswith(("Pe", "Ap"))] == []
