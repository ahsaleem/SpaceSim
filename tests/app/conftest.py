"""A headless Dear ImGui context: panels can be drawn in tests with no window and no GPU."""

from collections.abc import Callable, Iterator

import pytest
from imgui_bundle import imgui


class Frames:
    """Run draw callbacks inside real imgui frames."""

    def frame(self, draw: Callable[[], None], window: bool = True) -> None:
        imgui.new_frame()
        if window:
            imgui.begin("test")
        try:
            draw()
        finally:
            if window:
                imgui.end()
            imgui.render()

    def run(self, draw: Callable[[], None], frames: int = 3, window: bool = True) -> None:
        for _ in range(frames):
            self.frame(draw, window)


@pytest.fixture
def imgui_frames(monkeypatch: pytest.MonkeyPatch) -> Iterator[Frames]:
    ctx = imgui.create_context()
    io = imgui.get_io()
    io.display_size = imgui.ImVec2(1280, 800)
    io.delta_time = 1 / 60
    io.set_ini_filename("")  # never write imgui.ini
    io.fonts.add_font_default()
    io.backend_flags |= imgui.BackendFlags_.renderer_has_textures
    try:
        yield Frames()
    finally:
        imgui.destroy_context(ctx)
