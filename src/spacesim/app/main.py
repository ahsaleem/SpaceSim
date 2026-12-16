"""SpaceSim desktop viewer entry point (imgui-bundle shell with a ModernGL viewport)."""

from __future__ import annotations

import argparse

import moderngl
from imgui_bundle import hello_imgui, imgui

from spacesim.core.bodies import BodyKind
from spacesim.core.scenario import Scenario, load_scenario
from spacesim.core.world import World
from spacesim.render.camera import OrbitCamera
from spacesim.render.renderer import Renderer, RenderOptions
from spacesim.render.trails import Trails

DEFAULT_SCENARIO = "scenarios/earth_moon.toml"

DEFAULT_TIME_WARP = 1000.0  # until Task 6 adds time controls
SIM_WALL_BUDGET = 0.008  # s of CPU per frame for the integrator


def _default_camera(world: World) -> OrbitCamera:
    """Camera on the first star or planet, 4 radii out. Task 7 moves this to app/commands.py."""
    body = next((b for b in world.bodies if b.kind in (BodyKind.STAR, BodyKind.PLANET)), None)
    if body is None:
        return OrbitCamera()
    return OrbitCamera(
        target_id=body.id, distance=4.0 * body.radius, min_distance=1.05 * body.radius
    )


def _docking_params(viewport_gui, panel_gui) -> hello_imgui.DockingParams:
    params = hello_imgui.DockingParams()
    params.docking_splits = [
        hello_imgui.DockingSplit("MainDockSpace", "BottomSpace", imgui.Dir.down, 0.20),
        hello_imgui.DockingSplit("MainDockSpace", "LeftSpace", imgui.Dir.left, 0.20),
        hello_imgui.DockingSplit("MainDockSpace", "RightSpace", imgui.Dir.right, 0.25),
    ]

    def window(label: str, dock: str, gui) -> hello_imgui.DockableWindow:
        w = hello_imgui.DockableWindow()
        w.label = label
        w.dock_space_name = dock
        w.gui_function = gui
        return w

    params.dockable_windows = [
        window("Viewport", "MainDockSpace", viewport_gui),
        window("Bodies", "LeftSpace", lambda: panel_gui("Bodies")),
        window("Inspector", "RightSpace", lambda: panel_gui("Inspector")),
        window("Time", "BottomSpace", lambda: panel_gui("Time")),
        window("Events", "BottomSpace", lambda: panel_gui("Events")),
    ]
    return params


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="spacesim", description="SpaceSim 3D viewer")
    parser.add_argument("scenario", nargs="?", default=DEFAULT_SCENARIO)
    parser.add_argument("--frames", type=int, default=None, help="exit after N frames")
    args = parser.parse_args(argv)

    scenario: Scenario = load_scenario(args.scenario)
    sim = scenario.simulation
    sim.time_warp = DEFAULT_TIME_WARP
    camera = _default_camera(sim.world)
    options = RenderOptions()
    trails = Trails()  # Task 6 moves this into AppState
    gl: dict = {}
    frame = {"n": 0}

    def post_init() -> None:
        gl["renderer"] = Renderer(moderngl.create_context())

    def viewport_gui() -> None:
        avail = imgui.get_content_region_avail()
        w, h = int(avail.x), int(avail.y)
        if w < 1 or h < 1:
            return
        tex = gl["renderer"].render(sim.world, camera, w, h, options, None, trails)
        imgui.image(imgui.ImTextureRef(tex.glo), (w, h), uv0=(0, 1), uv1=(1, 0))

    def panel_gui(name: str) -> None:
        imgui.text(name if name != "Bodies" else f"{name}: {scenario.name}")

    def per_frame() -> None:
        sim.advance(imgui.get_io().delta_time, wall_budget=SIM_WALL_BUDGET)
        trails.record(sim.world)
        frame["n"] += 1
        if args.frames is not None and frame["n"] >= args.frames:
            hello_imgui.get_runner_params().app_shall_exit = True

    params = hello_imgui.RunnerParams()
    params.app_window_params.window_title = "SpaceSim"
    params.app_window_params.window_geometry.size = (1400, 900)
    params.imgui_window_params.default_imgui_window_type = (
        hello_imgui.DefaultImGuiWindowType.provide_full_screen_dock_space
    )
    params.imgui_window_params.enable_viewports = False
    params.docking_params = _docking_params(viewport_gui, panel_gui)
    params.callbacks.post_init = post_init
    params.callbacks.show_gui = per_frame

    gl_opts = params.renderer_backend_options.open_gl_options
    gl_opts.major_version = 3
    gl_opts.minor_version = 3
    gl_opts.use_core_profile = True
    gl_opts.use_forward_compat = True

    hello_imgui.run(params)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
