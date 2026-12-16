"""SpaceSim desktop viewer entry point (imgui-bundle shell with a ModernGL viewport)."""

from __future__ import annotations

import argparse

import moderngl
from imgui_bundle import hello_imgui, imgui

from spacesim.core.scenario import Scenario, load_scenario

DEFAULT_SCENARIO = "scenarios/earth_moon.toml"

_TEST_SIZE = (512, 512)


def _make_test_framebuffer(ctx: moderngl.Context) -> tuple[moderngl.Texture, moderngl.Framebuffer]:
    """Temporary spike framebuffer; Task 4 replaces it with a real Renderer."""
    tex = ctx.texture(_TEST_SIZE, 4)
    fbo = ctx.framebuffer(color_attachments=[tex])
    return tex, fbo


def _draw_test_framebuffer(fbo: moderngl.Framebuffer) -> None:
    """Dark blue background with an orange square in the middle."""
    w, h = fbo.size
    fbo.use()
    fbo.scissor = None
    fbo.clear(0.05, 0.08, 0.25, 1.0)
    fbo.scissor = (w // 4, h // 4, w // 2, h // 2)
    fbo.clear(0.95, 0.55, 0.1, 1.0)
    fbo.scissor = None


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
    gl: dict = {}
    frame = {"n": 0}

    def post_init() -> None:
        gl["ctx"] = moderngl.create_context()
        gl["tex"], gl["fbo"] = _make_test_framebuffer(gl["ctx"])

    def viewport_gui() -> None:
        avail = imgui.get_content_region_avail()
        _draw_test_framebuffer(gl["fbo"])
        size = (max(avail.x, 1.0), max(avail.y, 1.0))
        imgui.image(imgui.ImTextureRef(gl["tex"].glo), size, uv0=(0, 1), uv1=(1, 0))

    def panel_gui(name: str) -> None:
        imgui.text(name if name != "Bodies" else f"{name}: {scenario.name}")

    def per_frame() -> None:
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
