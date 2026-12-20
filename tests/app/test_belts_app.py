import math
from pathlib import Path

import numpy as np
import pytest

from spacesim.app import belt_dialog, commands
from spacesim.app.hierarchy_view import belts_by_anchor
from spacesim.app.settings import SETTINGS_FILE, load_options, save_options
from spacesim.app.state import AppState
from spacesim.core.belts import MAX_TOTAL_ROCKS, belt_elements, belt_positions, sync_belt_mu
from spacesim.core.bodies import Body, BodyKind, Rings
from spacesim.core.scenario import load_scenario
from spacesim.render.camera import OrbitCamera
from spacesim.render.renderer import RenderOptions
from spacesim.render.trails import Trails

RED = (0.5, 0.4, 0.3)


@pytest.fixture
def state():
    path = Path("scenarios/earth_moon.toml")
    s = AppState(load_scenario(path), path, OrbitCamera(), RenderOptions(), Trails())
    commands.focus(s, s.scenario.simulation.world.find("Earth").id)
    return s


def w(s):
    return s.scenario.simulation.world


def add(state, **over):
    earth = w(state).find("Earth").id
    args = {"parent": earth, "inner": 1e8, "outer": 2e8, "count": 500, "max_e": 0.1,
            "tilt": 0.0, "spread": 0.05, "color": RED}
    args.update(over)
    return commands.add_belt(state, **args)


def test_add_belt_validates_and_marks_dirty(state):
    state.dirty = False
    bid = add(state)
    assert state.dirty and state.selected_belt == bid and state.selected_id is None
    assert [b.id for b in w(state).belts] == [bid] and w(state).belts[0].mu > 0
    state.dirty = False
    for bad in ({"inner": 3e8}, {"count": 0}, {"max_e": 0.9}, {"parent": 9999}):
        with pytest.raises(ValueError):
            add(state, **bad)
    assert len(w(state).belts) == 1 and not state.dirty


def test_add_belt_over_total_cap_refused(state):
    add(state, count=20_000)
    add(state, count=20_000)
    state.dirty = False
    with pytest.raises(ValueError, match="limit"):
        add(state, count=MAX_TOTAL_ROCKS - 40_000 + 1)
    assert len(w(state).belts) == 2 and not state.dirty


def test_add_belt_unique_names_and_pair_parent(state):
    a = add(state)
    b = add(state)
    names = {x.name for x in w(state).belts}
    assert len(names) == 2
    world = w(state)
    earth, moon = world.find("Earth").id, world.find("Moon").id
    c = add(state, parent=(earth, moon), inner=1e9, outer=2e9)
    assert world.belts[-1].parent == (earth, moon) and c not in (a, b)


def test_edit_belt_regenerates_same_seed(state):
    bid = add(state)
    old = w(state).belts[0]
    before = belt_elements(old)["a"].copy()
    state.dirty = False
    commands.edit_belt(state, bid, outer=3e8, count=800, name="Ring")
    new = w(state).belts[0]
    assert new is not old and new.seed == old.seed and new.id == bid and new.mu == old.mu
    assert new.outer == 3e8 and new.count == 800 and new.name == "Ring" and state.dirty
    assert old.outer == 2e8 and old.count == 500  # the old belt is never mutated
    assert len(belt_elements(new)["a"]) == 800
    np.testing.assert_array_equal(belt_elements(old)["a"], before)
    # same seed: same random stream, so the first rocks keep their relative placement
    n = belt_elements(new)
    assert np.all(n["a"] <= 3e8) and np.all(n["a"] >= 1e8)


def test_edit_belt_name_or_colour_keeps_rocks_after_reepoch(state):
    bid = add(state)
    world = w(state)
    world.time = 5e5
    world.set_mass(world.find("Earth").id, 1.5 * world.find("Earth").mass)
    sync_belt_mu(world)  # re-epochs the belt: its epoch is no longer t = 0
    assert world.belts[0]._epoch_time == 5e5
    world.time = 7e5
    before = belt_positions(world, world.belts[0]).copy()
    commands.edit_belt(state, bid, name="Renamed")
    commands.edit_belt(state, bid, color=(0.1, 0.2, 0.3))
    np.testing.assert_array_equal(belt_positions(world, world.belts[0]), before)
    commands.edit_belt(state, bid, max_e=0.2)  # an orbital edit regenerates the rocks
    assert np.abs(belt_positions(world, world.belts[0]) - before).max() > 1e3


def test_edit_belt_bad_values_change_nothing(state):
    bid = add(state)
    old = w(state).belts[0]
    state.dirty = False
    for bad in ({"inner": 5e8}, {"count": 10**9}, {"name": " "}, {"bogus": 1}):
        with pytest.raises(ValueError):
            commands.edit_belt(state, bid, **bad)
    with pytest.raises(ValueError):
        commands.edit_belt(state, 999, count=3)
    assert w(state).belts[0] is old and not state.dirty
    add(state, count=20_000)
    add(state, count=20_000)
    with pytest.raises(ValueError, match="limit"):
        commands.edit_belt(state, bid, count=20_000)
    assert w(state).belts[0] is old


def test_remove_belt(state):
    bid = add(state)
    state.dirty = False
    commands.remove_belt(state, bid)
    assert not w(state).belts and state.selected_belt is None and state.dirty
    with pytest.raises(ValueError):
        commands.remove_belt(state, bid)


def test_select_belt_clears_body_selection_and_vice_versa(state):
    bid = add(state)
    commands.select(state, w(state).find("Moon").id)
    assert state.selected_belt is None and state.selected_id is not None
    commands.select_belt(state, bid)
    assert state.selected_belt == bid and state.selected_id is None
    commands.select(state, None)
    assert state.selected_belt is None


def test_belt_parent_removed_clears_selection(state):
    bid = add(state)
    commands.select_belt(state, bid)
    commands.remove_body(state, w(state).find("Earth").id)
    commands.sync_after_world_change(state)
    assert state.selected_belt is None and not w(state).belts
    texts = [e.text for e in state.scenario.simulation.events]
    assert any("removed with Earth" in t for t in texts)


def test_scenario_change_clears_belt_selection(state):
    bid = add(state)
    commands.select_belt(state, bid)
    assert commands.open_scenario(state, Path("scenarios/leo_to_geo.toml"))
    assert state.selected_belt is None


def test_set_rings_and_comet_commands(state):
    world = w(state)
    earth, moon = world.find("Earth"), world.find("Moon")
    iss = world.find("ISS")
    state.dirty = False
    rings = Rings(1.5 * earth.radius, 2.5 * earth.radius)
    edits = world.edits
    commands.set_rings(state, earth.id, rings)
    assert earth.rings is rings and state.dirty
    assert world.edits > edits  # the world was invalidated
    state.dirty = False
    with pytest.raises(ValueError):
        commands.set_rings(state, earth.id, Rings(0.5 * earth.radius, earth.radius))
    assert earth.rings is rings and not state.dirty
    commands.set_rings(state, earth.id, None)
    assert earth.rings is None
    commands.set_comet(state, iss.id, True)
    assert iss.comet
    commands.set_comet(state, iss.id, False)
    assert not iss.comet
    with pytest.raises(ValueError):
        commands.set_comet(state, moon.id, True)
    assert not moon.comet


def test_add_body_clears_belt_selection(state):
    bid = add(state)
    commands.select_belt(state, bid)
    body = Body("Rock", BodyKind.ASTEROID, 1e12, 1e3)
    from spacesim.core.kepler import OrbitalElements

    commands.add_body(state, body, w(state).find("Earth").id, OrbitalElements.from_a(4e7, 0.0))
    assert state.selected_belt is None


def test_belts_by_anchor_pair_goes_to_heavier(state):
    world = w(state)
    earth, moon = world.find("Earth").id, world.find("Moon").id
    a = add(state)
    b = add(state, parent=(moon, earth), inner=1e9, outer=2e9)
    got = belts_by_anchor(world)
    assert [x.id for x in got[earth]] == [a, b] and moon not in got


def test_belt_dialog_parent_choices_include_pairs(state):
    world = w(state)
    earth = world.find("Earth").id
    choices = belt_dialog.parent_choices(world)
    assert ("Earth", earth) in choices
    pair = [c for c in choices if isinstance(c[1], tuple)]
    for label, ids in pair:
        assert label.startswith("Pair: ")


def test_belt_dialog_parse_fields_typed_and_errors():
    fields = belt_dialog.parse_fields(
        {"inner": "2 AU", "outer": "3", "count": "1,000", "max_e": "0.2", "tilt": "10", "spread": "5 deg"}
    )
    assert fields["inner"] == pytest.approx(2 * 1.495978707e11)
    assert fields["outer"] == pytest.approx(3 * 1.495978707e11)
    assert fields["count"] == 1000 and fields["max_e"] == 0.2
    assert fields["tilt"] == pytest.approx(math.radians(10)) and fields["spread"] == pytest.approx(math.radians(5))
    with pytest.raises(ValueError, match="count"):
        belt_dialog.parse_fields({"inner": "1", "outer": "2", "count": "x", "max_e": "0", "tilt": "0", "spread": "0"})
    with pytest.raises(ValueError, match="inner"):
        belt_dialog.parse_fields({"inner": "abc", "outer": "2", "count": "5", "max_e": "0", "tilt": "0", "spread": "0"})


def test_render_toggles_persist(tmp_path):
    path = tmp_path / SETTINGS_FILE
    save_options(RenderOptions(show_belts=False, show_rings=False, show_tails=False), path)
    got = load_options(path)
    assert not got.show_belts and not got.show_rings and not got.show_tails


def test_typed_edits_are_kept_per_field_when_moving_between_fields(state):
    from spacesim.app import panels

    bid = add(state)
    committed = []
    ka, kb = ("belt", bid, "inner"), ("belt", bid, "outer")
    panels._belt_edit.update(texts={}, key=None, error="")
    # frame 1: A is active and typed; frame 2: B becomes active and typed while A is deactivated
    panels._edit_record(ka, "1.5e8 m")
    assert panels._edit_text(ka, "x") == "1.5e8 m"
    panels._edit_record(kb, "2.5e8 m")
    panels._edit_finish(ka, "1.5e8 m", committed.append)
    assert committed == ["1.5e8 m"]
    assert panels._edit_text(kb, "shown") == "2.5e8 m"  # B's tracked text survived A's commit
    panels._edit_finish(kb, "2.5e8 m", committed.append)
    assert committed == ["1.5e8 m", "2.5e8 m"] and panels._edit_text(kb, "shown") == "shown"
    panels._edit_record(ka, "stale")
    assert panels._edit_text(("belt", bid + 1, "inner"), "s") == "s" and not panels._belt_edit["texts"]
