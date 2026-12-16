"""The New simulation modal and the Unsaved changes prompt."""

from __future__ import annotations

from imgui_bundle import imgui

from spacesim.app import dialogs, session
from spacesim.app.add_body import MASS_UNITS, RADIUS_UNITS, central_from_text
from spacesim.app.session import CentralBody, Template
from spacesim.app.state import AppState
from spacesim.app.widgets import ERROR_COLOR, texture_picker

NEW_POPUP = "New simulation"
UNSAVED_POPUP = "Unsaved changes"

_TEMPLATES = [
    (Template.EMPTY, "Empty"),
    (Template.SINGLE_PLANET, "Single planet"),
    (Template.EARTH_MOON, "Earth-Moon"),
    (Template.SOLAR_SYSTEM, "Solar system"),
]
_dlg: dict = {"open": False}
_prompt: dict = {"open": False}


def request_new() -> None:
    """Open the New simulation dialog (from draw, in its own ID scope)."""
    earth = CentralBody()
    _dlg.update(
        open=True,
        name="New simulation",
        template=0,
        planet=earth.name,
        mass="1",
        mass_unit="Earth masses",
        radius="1",
        radius_unit="Earth radii",
        day="0.9973",
        texture=earth.texture,
        error="",
    )


def _create(state: AppState) -> bool:
    template, _ = _TEMPLATES[_dlg["template"]]
    name = _dlg["name"].strip()
    if not name:
        _dlg["error"] = "Name must not be empty"
        return False
    central = None
    if template is Template.SINGLE_PLANET:
        try:
            central = central_from_text(
                _dlg["planet"], _dlg["mass"], _dlg["mass_unit"], _dlg["radius"],
                _dlg["radius_unit"], _dlg["day"], _dlg["texture"],
            )  # fmt: skip
        except ValueError as err:
            _dlg["error"] = str(err)
            return False
    session.new_simulation(state, template, name, central)
    return True


def _unit_row(label: str, text_key: str, unit_key: str, units: dict) -> None:
    imgui.set_next_item_width(140)
    _, _dlg[text_key] = imgui.input_text(f"##{label}", _dlg[text_key])
    imgui.same_line()
    names = list(units)
    imgui.set_next_item_width(120)
    chosen, row = imgui.combo(label, names.index(_dlg[unit_key]), names)
    if chosen:
        _dlg[unit_key] = names[row]


def draw_new(state: AppState) -> None:
    """Draw the New simulation modal. Call once per frame from the top level of the GUI."""
    if _dlg["open"]:
        _dlg["open"] = False
        imgui.open_popup(NEW_POPUP)
    opened, _ = imgui.begin_popup_modal(NEW_POPUP, None, imgui.WindowFlags_.always_auto_resize)
    if not opened:
        return
    _, _dlg["name"] = imgui.input_text("Name", _dlg["name"])
    _, _dlg["template"] = imgui.combo("Starting point", _dlg["template"], [n for _, n in _TEMPLATES])
    if _TEMPLATES[_dlg["template"]][0] is Template.SINGLE_PLANET:
        imgui.separator()
        _, _dlg["planet"] = imgui.input_text("Planet name", _dlg["planet"])
        _unit_row("Mass", "mass", "mass_unit", MASS_UNITS)
        _unit_row("Radius", "radius", "radius_unit", RADIUS_UNITS)
        imgui.set_next_item_width(140)
        _, _dlg["day"] = imgui.input_text("Day length (days; 0 = no spin)", _dlg["day"])
        if imgui.is_item_hovered():
            imgui.set_tooltip("Days, or with a unit such as 24 h or 3600 s")
        texture, message = texture_picker(_dlg["texture"])
        if message or texture != _dlg["texture"]:
            _dlg["error"] = message  # a new pick clears the old texture error
        _dlg["texture"] = texture
    if _dlg["error"]:
        imgui.text_colored(ERROR_COLOR, _dlg["error"])
    if imgui.button("Create") and _create(state):
        imgui.close_current_popup()
    imgui.same_line()
    if imgui.button("Cancel"):
        imgui.close_current_popup()
    imgui.end_popup()


def draw_unsaved(state: AppState) -> None:
    """Draw the Save / Don't save / Cancel prompt while an action is pending."""
    if state.pending is not None and not _prompt["open"]:
        _prompt["open"] = True
        imgui.open_popup(UNSAVED_POPUP)
    opened, _ = imgui.begin_popup_modal(UNSAVED_POPUP, None, imgui.WindowFlags_.always_auto_resize)
    if not opened:
        return
    imgui.text(f"Save changes to {state.scenario.name}?")
    choice = None
    if imgui.button("Save"):
        choice = "save"
    imgui.same_line()
    if imgui.button("Don't save"):
        choice = "discard"
    imgui.same_line()
    if imgui.button("Cancel"):
        choice = "cancel"
    if choice is not None:
        _prompt["open"] = False
        imgui.close_current_popup()
    imgui.end_popup()
    if choice is not None:
        action = session.resolve(state, choice, dialogs.save)
        if action is not None:
            dialogs.perform(state, action)

