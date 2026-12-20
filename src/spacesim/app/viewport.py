"""Viewport panel: the rendered scene, mouse orbit/zoom/pick/focus, and body labels."""

from __future__ import annotations

from dataclasses import dataclass

from imgui_bundle import imgui

from spacesim.app import add_body_dialog, commands, dialogs, panels, session
from spacesim.app.hierarchy_view import focus_choices
from spacesim.app.prediction_view import displayed_path, prediction_markers
from spacesim.app.state import AppState, Pending
from spacesim.render.renderer import Renderer

CLICK_SLOP_PX = 4.0  # a press that moves less than this before release is a click
LABEL_OFFSET_PX = (6.0, -6.0)  # label anchor relative to the body centre
FOCUS_COMBO_OFFSET_PX = 8.0
FOCUS_COMBO_WIDTH = 200.0
LABEL_COLOR = (0.85, 0.9, 1.0, 0.9)


@dataclass
class Viewport:
    renderer: Renderer
    _press: tuple[float, float] | None = None  # mouse position at left-button press
    _dragged: bool = False
    _filter: str = ""
    _combo_rect: tuple[float, float, float, float] | None = None  # last frame, screen px

    def show(self, state: AppState) -> None:
        panels.time_toolbar(state)  # a row above the image; the image takes what is left
        avail = imgui.get_content_region_avail()
        w, h = int(avail.x), int(avail.y)
        if w < 1 or h < 1:
            return
        top_left = imgui.get_cursor_screen_pos()
        # The invisible button reserves the image area, so input can be handled (and the camera
        # updated) before render(): the image and the labels then use the same camera.
        imgui.invisible_button("##viewport_image", (w, h))
        if imgui.is_item_hovered() and not self._over_combo():
            self._mouse(state, top_left.x, top_left.y, w, h)
        else:
            self._press = None
        if imgui.is_window_focused() or imgui.is_window_hovered():
            self._shortcuts(state)

        world = state.scenario.simulation.world
        tex = self.renderer.render(
            world,
            state.camera,
            w,
            h,
            state.options,
            state.selected_id,
            state.trails,
            state.ghost,
            displayed_path(state),
        )
        if tex is None:
            return
        draw = imgui.get_window_draw_list()
        bottom_right = imgui.ImVec2(top_left.x + w, top_left.y + h)
        draw.add_image(
            imgui.ImTextureRef(tex.glo), top_left, bottom_right, imgui.ImVec2(0, 1), imgui.ImVec2(1, 0)
        )
        if state.options.show_labels:
            self._labels(state, top_left.x, top_left.y, w, h)
        self._prediction_labels(state, top_left.x, top_left.y, w, h)
        self._focus_combo(state, top_left)

    def _over_combo(self) -> bool:
        """The combo is drawn after the input is handled, so use where it was last frame."""
        if self._combo_rect is None:
            return False
        mouse = imgui.get_mouse_pos()
        x0, y0, x1, y1 = self._combo_rect
        return x0 <= mouse.x <= x1 and y0 <= mouse.y <= y1

    def _focus_combo(self, state: AppState, top_left: imgui.ImVec2) -> None:
        """The camera-target dropdown, drawn over the image's top-left corner."""
        world = state.scenario.simulation.world
        choices = focus_choices(world)
        current = next((name.strip() for i, name in choices if i == state.camera.target_id), None)
        offset = FOCUS_COMBO_OFFSET_PX
        imgui.set_cursor_screen_pos((top_left.x + offset, top_left.y + offset))
        imgui.text_colored(imgui.ImVec4(*LABEL_COLOR), "Focus:")
        imgui.same_line()
        imgui.set_next_item_width(FOCUS_COMBO_WIDTH)
        if imgui.begin_combo("##focus", current or "(nothing)"):
            _, self._filter = imgui.input_text_with_hint("##focus_filter", "filter", self._filter)
            needle = self._filter.strip().lower()
            for body_id, name in choices:
                if needle and needle not in name.lower():
                    continue
                imgui.push_id(body_id)
                if imgui.selectable(name, body_id == state.camera.target_id)[0]:
                    commands.focus(state, body_id)
                imgui.pop_id()
            imgui.end_combo()
        low, high = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        self._combo_rect = (top_left.x, low.y, high.x, high.y)

    def _shortcuts(self, state: AppState) -> None:
        io = imgui.get_io()
        if io.want_text_input:
            return
        pressed = imgui.is_key_pressed
        Key = imgui.Key
        if io.key_ctrl:
            if pressed(Key.a, False):
                add_body_dialog.request_open(state)
            elif pressed(Key.s, False):
                dialogs.save(state)
            elif pressed(Key.o, False):
                dialogs.act(state, Pending.OPEN)
            elif pressed(Key.n, False):
                dialogs.act(state, Pending.NEW)
            elif pressed(Key.r, False):
                session.reset_to_start(state)
            return
        if pressed(Key.space, False):
            commands.toggle_pause(state)
        if pressed(Key.period, False):
            commands.warp_up(state)
        if pressed(Key.comma, False):
            commands.warp_down(state)
        if pressed(Key.home, False):
            commands.focus_default(state)
        if state.selected_belt is not None and pressed(Key.delete, False):
            commands.remove_belt(state, state.selected_belt)
        if state.selected_id is None:
            return
        if pressed(Key.f, False):
            commands.focus(state, state.selected_id)
        if pressed(Key.delete, False):
            panels.request_remove(state.selected_id)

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

    def _prediction_labels(self, state: AppState, left: float, top: float, w: int, h: int) -> None:
        """Node, apsis and encounter labels: part of the plan, so shown even with Labels off."""
        draw = imgui.get_window_draw_list()
        color = imgui.get_color_u32(imgui.ImVec4(*LABEL_COLOR))
        dx, dy = LABEL_OFFSET_PX
        for text, x, y in prediction_markers(state, w, h):
            draw.add_text(imgui.ImVec2(left + x + dx, top + y + dy), color, text)
