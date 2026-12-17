"""Headless draw tests: every widget call runs once under a real imgui context (no GPU)."""

from pathlib import Path

from imgui_bundle import imgui

from spacesim.app import commands, engine_panel, panels, tle_dialog
from spacesim.app.prediction_view import update_prediction
from spacesim.app.state import AppState
from spacesim.app.viewport import Viewport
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
