"""Headless draw tests: every widget call runs once under a real imgui context (no GPU)."""

from pathlib import Path

import pytest
from imgui_bundle import imgui

from spacesim.app import belt_dialog, commands, engine_panel, panels, tle_dialog
from spacesim.app.hierarchy_view import belts_by_anchor
from spacesim.app.prediction_view import update_prediction
from spacesim.app.state import AppState
from spacesim.app.viewport import Viewport
from spacesim.core.bodies import Rings
from spacesim.core.scenario import load_scenario
from spacesim.render.camera import OrbitCamera
from spacesim.render.renderer import RenderOptions
from spacesim.render.trails import Trails


def leo_state() -> AppState:
    path = Path("scenarios/leo_to_geo.toml")
    state = AppState(load_scenario(path), path, OrbitCamera(), RenderOptions(), Trails())
    craft = state.scenario.simulation.world.find("Transfer Stage")
    commands.select(state, craft.id)
    return state


def test_engine_section_draws_craft_with_two_nodes(imgui_frames):
    state = leo_state()
    body = state.scenario.simulation.world.find("Transfer Stage")
    assert body.engine is not None and len(body.maneuvers) == 2
    imgui_frames.run(lambda: engine_panel.engine_section(state, body), frames=5)


def test_engine_section_add_engine_on_massless_satellite_is_an_inline_error(imgui_frames, monkeypatch):
    state = leo_state()
    world = state.scenario.simulation.world
    sat = world.find("Transfer Stage")
    sat.engine, sat.maneuvers, sat.mass = None, [], 0.0
    monkeypatch.setattr(imgui, "button", lambda label, *a, **k: label == "Add engine")
    imgui_frames.run(lambda: engine_panel.engine_section(state, sat), frames=2)
    assert sat.engine is None
    error = engine_panel._edits[(sat.id, "add_engine")]["error"]
    assert "mass" in error


def test_tle_dialog_draws_all_three_tabs(imgui_frames, monkeypatch):
    state = leo_state()
    chosen = {"label": "Paste"}
    real = imgui.begin_tab_item

    def pick(label, *args, **kwargs):
        flags = imgui.TabItemFlags_.set_selected if label == chosen["label"] else imgui.TabItemFlags_.none
        return real(label, None, flags)

    monkeypatch.setattr(imgui, "begin_tab_item", pick)
    tle_dialog.request_open()
    for label in ("Paste", "File", "CelesTrak"):
        chosen["label"] = label
        imgui_frames.run(lambda: tle_dialog.draw(state), frames=3, window=False)
    assert tle_dialog._dlg["tab"] == 2


def test_viewport_prediction_labels_draw(imgui_frames):
    state = leo_state()
    for _ in range(4000):
        update_prediction(state, 0.0, slice_s=1.0)
        if state.prediction.path.done:
            break
    assert state.prediction.path.done

    body = state.scenario.simulation.world.find("Transfer Stage")

    def draw() -> None:  # the Inspector's Engine section and the viewport share each frame
        engine_panel.engine_section(state, body)
        Viewport._prediction_labels(None, state, 0.0, 0.0, 800, 600)

    imgui_frames.run(draw, frames=2)


def test_inspector_physics_section_smoke(imgui_frames):
    state = leo_state()
    world = state.scenario.simulation.world
    earth, sat = world.find("Earth"), world.find("Transfer Stage")
    sat.drag = 0.02
    for body in (earth, sat):
        commands.select(state, body.id)
        imgui_frames.run(lambda: panels.inspector_panel(state), frames=3)
    assert panels._physics_edit["error"] == ""


def belt_state() -> AppState:
    state = leo_state()
    world = state.scenario.simulation.world
    earth = world.find("Earth")
    commands.add_belt(state, earth.id, 1e8, 2e8, 300, 0.1, 0.0, 0.05, (0.6, 0.5, 0.4))
    commands.set_rings(state, earth.id, Rings(1.5 * earth.radius, 2.5 * earth.radius))
    commands.set_comet(state, world.find("Transfer Stage").id, True)
    return state


def test_bodies_menu_lists_belt_and_selects_it(imgui_frames, monkeypatch):
    state = belt_state()
    world = state.scenario.simulation.world
    belt = world.belts[0]
    shown = []

    def pick(label, *args, **kwargs):
        shown.append(label)
        return True, True

    imgui_frames.run(lambda: panels._bodies_menu(state), frames=2)  # the full menu draws
    monkeypatch.setattr(imgui, "menu_item", pick)
    imgui_frames.run(lambda: panels._menu_belts(state, belts_by_anchor(world)[world.find("Earth").id]), frames=1)
    assert shown == [f"{belt.name} (belt, 300 rocks)"] and state.selected_belt == belt.id


def test_bodies_panel_tree_and_inspector_for_belt(imgui_frames):
    state = belt_state()
    imgui_frames.run(lambda: panels.bodies_panel(state), frames=2)
    belt = state.scenario.simulation.world.belts[0]
    commands.select_belt(state, belt.id)
    imgui_frames.run(lambda: panels.inspector_panel(state), frames=3)
    assert panels._belt_edit["error"] == ""


def test_inspector_ringed_planet_and_comet(imgui_frames, monkeypatch):
    state = belt_state()
    world = state.scenario.simulation.world
    earth, stage = world.find("Earth"), world.find("Transfer Stage")
    for name in ("Earth", "Transfer Stage"):
        commands.select(state, world.find(name).id)
        imgui_frames.run(lambda: panels.inspector_panel(state), frames=3)
    assert earth.rings is not None and stage.comet  # drawing alone changes nothing
    # a planet with no rings shows "Add rings"; pressing it gives rings and invalidates the world
    earth.rings = None
    commands.select(state, earth.id)
    real_button, real_checkbox = imgui.button, imgui.checkbox
    monkeypatch.setattr(imgui, "button", lambda label, *a, **k: label == "Add rings" or real_button(label, *a, **k))
    edits = world.edits
    imgui_frames.run(lambda: panels.inspector_panel(state), frames=1)
    assert earth.rings is not None and earth.rings.inner == pytest.approx(1.5 * earth.radius)
    assert world.edits > edits
    # unticking "Comet" on the craft turns its tail off
    monkeypatch.setattr(imgui, "button", real_button)
    monkeypatch.setattr(
        imgui, "checkbox",
        lambda label, value, *a, **k: (True, not value) if label == "Comet" else real_checkbox(label, value, *a, **k),
    )
    commands.select(state, stage.id)
    imgui_frames.run(lambda: panels.inspector_panel(state), frames=1)
    assert not stage.comet


def test_belt_remove_asks_first(imgui_frames, monkeypatch):
    state = belt_state()
    world = state.scenario.simulation.world
    belt = world.belts[0]
    commands.select_belt(state, belt.id)
    real_button = imgui.button
    monkeypatch.setattr(imgui, "button", lambda label, *a, **k: label == "Remove belt..." or real_button(label, *a, **k))
    imgui_frames.run(lambda: panels.inspector_panel(state), frames=1)
    assert world.belts == [belt]  # only asked
    monkeypatch.setattr(imgui, "button", lambda label, *a, **k: label == "Cancel")
    imgui_frames.run(lambda: panels.draw_remove_dialog(state), frames=2, window=False)
    assert world.belts == [belt]  # cancelled
    panels.request_remove_belt(belt.id)  # what the Delete key does with a belt selected
    monkeypatch.setattr(imgui, "button", lambda label, *a, **k: label == "Remove")
    imgui_frames.run(lambda: panels.draw_remove_dialog(state), frames=2, window=False)
    assert world.belts == [] and state.selected_belt is None


def test_add_belt_dialog_draws_and_adds(imgui_frames, monkeypatch):
    state = leo_state()
    belt_dialog.request_open(state)
    imgui_frames.run(lambda: belt_dialog.draw(state), frames=3, window=False)
    assert belt_dialog._dlg["choices"]
    belt_dialog._dlg["texts"]["inner"] = "abc"
    monkeypatch.setattr(imgui, "button", lambda label, *a, **k: label == "Add")
    imgui_frames.run(lambda: belt_dialog.draw(state), frames=2, window=False)
    assert "inner" in belt_dialog._dlg["error"] and not state.scenario.simulation.world.belts
    belt_dialog._dlg["texts"]["inner"] = "400000 km"
    belt_dialog._dlg["texts"]["outer"] = "800000 km"
    imgui_frames.run(lambda: belt_dialog.draw(state), frames=1, window=False)
    assert len(state.scenario.simulation.world.belts) >= 1


def test_settings_rendering_toggles_draw(imgui_frames):
    state = leo_state()
    imgui_frames.run(lambda: panels.lighting_panel(state), frames=3)
    assert state.options.show_belts and state.options.show_rings and state.options.show_tails
