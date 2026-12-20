"""SpaceSim desktop viewer entry point (imgui-bundle shell with a ModernGL viewport)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import moderngl
from imgui_bundle import hello_imgui, imgui

from spacesim.app import (
    add_body_dialog,
    belt_dialog,
    commands,
    dialogs,
    new_sim_dialog,
    panels,
    tle_dialog,
)
from spacesim.app.prediction_view import update_prediction
from spacesim.app.settings import SETTINGS_FILE, load_options, save_options
from spacesim.app.state import AppState, Pending
from spacesim.app.viewport import Viewport
from spacesim.core.scenario import load_scenario
from spacesim.paths import SCENARIO_DIR
from spacesim.render.camera import OrbitCamera
from spacesim.render.renderer import Renderer
from spacesim.render.trails import Trails

DEFAULT_SCENARIO = SCENARIO_DIR / "earth_moon.toml"

INITIAL_TIME_WARP = 1e3  # one of commands.WARP_STEPS
SIM_WALL_BUDGET = 0.008  # s of CPU per frame for the integrator


def _docking_params(state: AppState, viewport_gui) -> hello_imgui.DockingParams:
    params = hello_imgui.DockingParams()
    params.docking_splits = [
        hello_imgui.DockingSplit("MainDockSpace", "BottomSpace", imgui.Dir.down, 0.20),
        hello_imgui.DockingSplit("MainDockSpace", "LeftSpace", imgui.Dir.left, 0.20),
        hello_imgui.DockingSplit("MainDockSpace", "RightSpace", imgui.Dir.right, 0.25),
    ]

    def window(
        label: str, dock: str, gui, closable: bool = False
    ) -> hello_imgui.DockableWindow:
        w = hello_imgui.DockableWindow()
        w.label = label
        w.dock_space_name = dock
        w.gui_function = gui
        w.can_be_closed = closable  # only panels the View menu can reopen may be closed
        return w

    params.dockable_windows = [
        window("Viewport", "MainDockSpace", viewport_gui),
        window("Bodies", "LeftSpace", lambda: panels.bodies_panel(state)),
        window("Inspector", "RightSpace", lambda: panels.inspector_panel(state)),
        window("Events", "BottomSpace", lambda: panels.events_panel(state)),
        window(
            panels.LIGHTING_WINDOW,
            "RightSpace",
            lambda: panels.lighting_panel(state),
            closable=True,
        ),
    ]
    return params


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="spacesim", description="SpaceSim 3D viewer")
    parser.add_argument("scenario", nargs="?", default=str(DEFAULT_SCENARIO))
    parser.add_argument("--frames", type=int, default=None, help="exit after N frames")
    args = parser.parse_args(argv)

    path = Path(args.scenario)
    settings_path = Path.cwd() / SETTINGS_FILE
    options = load_options(settings_path)
    state = AppState(
        load_scenario(path), path, OrbitCamera(), options, Trails(options.trail_length)
    )
    state.scenario.simulation.time_warp = INITIAL_TIME_WARP
    state.take_snapshot()
    commands.focus_default(state)
    gl: dict = {}
    frame = {"n": 0}

    def post_init() -> None:
        gl["viewport"] = Viewport(Renderer(moderngl.create_context()))

    def per_frame() -> None:
        runner = hello_imgui.get_runner_params()
        if runner.app_shall_exit and not dialogs.quit_approved():
            # window close button (or anything else): ask first if there are unsaved changes
            runner.app_shall_exit = False
            dialogs.act(state, Pending.QUIT)
        new_sim_dialog.draw_unsaved(state)
        new_sim_dialog.draw_new(state)
        add_body_dialog.draw(state)
        belt_dialog.draw(state)
        tle_dialog.draw(state)
        panels.draw_remove_dialog(state)
        panels.draw_settings_dialog(state)
        sim = state.scenario.simulation
        sim.advance(imgui.get_io().delta_time, wall_budget=SIM_WALL_BUDGET)
        state.trails.record(sim.world)
        commands.sync_after_world_change(state)
        update_prediction(state, time.perf_counter())
        frame["n"] += 1
        if args.frames is not None and frame["n"] >= args.frames:
            dialogs.perform(state, Pending.QUIT)

    params = hello_imgui.RunnerParams()
    params.app_window_params.window_title = "SpaceSim"
    params.app_window_params.window_geometry.size = (1400, 900)
    params.imgui_window_params.default_imgui_window_type = (
        hello_imgui.DefaultImGuiWindowType.provide_full_screen_dock_space
    )
    params.imgui_window_params.enable_viewports = False
    params.imgui_window_params.show_menu_bar = True
    # our own File (with Quit) and View menus replace hello_imgui's App and View menus
    params.imgui_window_params.show_menu_app = False
    params.imgui_window_params.show_menu_view = False
    params.imgui_window_params.show_status_bar = True
    params.imgui_window_params.remember_status_bar_settings = False
    params.docking_params = _docking_params(state, lambda: gl["viewport"].show(state))
    params.callbacks.post_init = post_init
    params.callbacks.before_exit = lambda: save_options(state.options, settings_path)
    params.callbacks.show_gui = per_frame
    params.callbacks.show_menus = lambda: panels.menu_bar(state)
    params.callbacks.show_status = lambda: panels.status_bar(state)

    params.fps_idling.enable_idling = False  # idling starves the fixed per-frame sim budget

    gl_opts = params.renderer_backend_options.open_gl_options
    gl_opts.major_version = 3
    gl_opts.minor_version = 3
    gl_opts.use_core_profile = True
    gl_opts.use_forward_compat = True

    hello_imgui.run(params)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
