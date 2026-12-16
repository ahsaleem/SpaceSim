"""Viewport panel: the rendered scene, mouse orbit/zoom/pick/focus, and body labels."""

from __future__ import annotations

from dataclasses import dataclass

from imgui_bundle import imgui

from spacesim.app import commands
from spacesim.app.state import AppState
from spacesim.render.renderer import Renderer

CLICK_SLOP_PX = 4.0  # a press that moves less than this before release is a click
LABEL_OFFSET_PX = (6.0, -6.0)  # label anchor relative to the body centre
LABEL_COLOR = (0.85, 0.9, 1.0, 0.9)


@dataclass
class Viewport:
    renderer: Renderer
    _press: tuple[float, float] | None = None  # mouse position at left-button press
    _dragged: bool = False

    def show(self, state: AppState) -> None:
        avail = imgui.get_content_region_avail()
        w, h = int(avail.x), int(avail.y)
        if w < 1 or h < 1:
            return
        world = state.scenario.simulation.world
        tex = self.renderer.render(
            world, state.camera, w, h, state.options, state.selected_id, state.trails
        )
        if tex is None:
            return
        top_left = imgui.get_cursor_screen_pos()
        imgui.image(imgui.ImTextureRef(tex.glo), (w, h), uv0=(0, 1), uv1=(1, 0))
        if imgui.is_item_hovered():
            self._mouse(state, top_left.x, top_left.y, w, h)
        else:
            self._press = None
        self._labels(state, top_left.x, top_left.y, w, h)

    def _mouse(self, state: AppState, left: float, top: float, w: int, h: int) -> None:
        io = imgui.get_io()
        mouse = imgui.get_mouse_pos()
        x, y = mouse.x - left, mouse.y - top
        button = imgui.MouseButton_.left

        if io.mouse_wheel:
            state.camera.zoom(io.mouse_wheel)
        if imgui.is_mouse_double_clicked(button):
            body_id = commands.pick_body(state, self.renderer.last_draw, x, y, w, h)
            if body_id is not None:
                commands.select(state, body_id)
                commands.focus(state, body_id)
        if imgui.is_mouse_clicked(button):
            self._press, self._dragged = (mouse.x, mouse.y), False
        if self._press is None:
            return
        if imgui.is_mouse_down(button):
            px, py = self._press
            if not self._dragged and max(abs(mouse.x - px), abs(mouse.y - py)) >= CLICK_SLOP_PX:
                self._dragged = True
            if self._dragged:
                state.camera.orbit(io.mouse_delta.x, io.mouse_delta.y)
        elif imgui.is_mouse_released(button):
            if not self._dragged:
                commands.select(
                    state, commands.pick_body(state, self.renderer.last_draw, x, y, w, h)
                )
            self._press = None

    def _labels(self, state: AppState, left: float, top: float, w: int, h: int) -> None:
        draw = imgui.get_window_draw_list()
        color = imgui.get_color_u32(imgui.ImVec4(*LABEL_COLOR))
        dx, dy = LABEL_OFFSET_PX
        for name, x, y in commands.label_positions(state, self.renderer.last_draw, w, h):
            draw.add_text(imgui.ImVec2(left + x + dx, top + y + dy), color, name)
