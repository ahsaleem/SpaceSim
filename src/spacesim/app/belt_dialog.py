"""The Add belt modal: parent (a body or a tight pair), extent, count and scatter."""

from __future__ import annotations

import math

from imgui_bundle import imgui

from spacesim.app import commands
from spacesim.app.state import AppState
from spacesim.app.widgets import ERROR_COLOR
from spacesim.core.belts import MAX_BELT_COUNT
from spacesim.core.hierarchy import tight_binaries
from spacesim.core.units import AU, parse_quantity
from spacesim.core.world import World

POPUP = "Add belt"
DEFAULT_COLOR = (0.6, 0.55, 0.5)

_dlg: dict = {"request": False}

# (key, label, default unit for a bare number, tooltip)
_FIELDS = (
    ("inner", "Inner radius", "AU", "From the parent's centre, e.g. 2.2 AU or 400000 km"),
    ("outer", "Outer radius", "AU", "Must be larger than the inner radius"),
    ("count", "Rocks", "", f"1 to {MAX_BELT_COUNT:,}"),
    ("max_e", "Max eccentricity", "", "0 to 0.3"),
    ("tilt", "Tilt (deg)", "deg", "Tilt of the belt's mean plane, 0 to 180"),
    ("spread", "Spread (deg)", "deg", "1-sigma inclination scatter, 0 to 90"),
)


def parent_choices(world: World) -> list[tuple[str, int | tuple[int, int]]]:
    """(label, parent) for each massive body, then "Pair: A + B" for each tight binary."""
    out: list[tuple[str, int | tuple[int, int]]] = [
        (b.name, b.id) for b in world.bodies if b.is_massive
    ]
    for first, second in tight_binaries(world):
        out.append((f"Pair: {world.get(first).name} + {world.get(second).name}", (first, second)))
    return out


def parse_fields(texts: dict[str, str]) -> dict:
    """Typed belt fields in SI / radians from the dialog texts. Raises ValueError naming the field."""
    out: dict = {}
    for key, _, unit, _ in _FIELDS:
        text = texts[key].strip().replace(",", "")
        try:
            if key == "count":
                out[key] = int(text)
            elif unit:
                out[key] = parse_quantity(text, unit)
            else:
                out[key] = float(text)
                if not math.isfinite(out[key]):
                    raise ValueError("must be finite")
        except ValueError as err:
            reason = "must be a whole number" if key == "count" else str(err)
            raise ValueError(f"{key}: {reason}") from None
    return out


def distance_text(m: float) -> str:
    """A distance as parseable text with its unit ("2.2 AU" from 0.01 AU up, else km)."""
    if abs(m) >= 0.01 * AU:
        return f"{m / AU:.6g} AU"
    return f"{m / 1e3:.6g} km"


def request_open(state: AppState) -> None:
    """Ask for the dialog to open (it opens from draw, in its own ID scope)."""
    _dlg["request"] = True


def _reset(state: AppState) -> None:
    world = state.scenario.simulation.world
    choices = parent_choices(world)
    row = 0
    if state.selected_id is not None:  # start at the selected body when it can be a parent
        row = next((k for k, c in enumerate(choices) if c[1] == state.selected_id), 0)
    _dlg.update(
        choices=choices,
        row=row,
        color=DEFAULT_COLOR,
        error="",
        texts={
            "inner": distance_text(2.2 * AU),
            "outer": distance_text(3.2 * AU),
            "count": "2000",
            "max_e": "0.1",
            "tilt": "0",
            "spread": f"{math.degrees(0.05):.3g}",
        },
    )


def _add(state: AppState) -> bool:
    world = state.scenario.simulation.world
    live = {b.id for b in world.bodies}
    choices = _dlg["choices"]
    if not choices:
        _dlg["error"] = "There is no massive body to orbit."
        return False
    _, parent = choices[_dlg["row"]]
    ids = parent if isinstance(parent, tuple) else (parent,)
    if not live.issuperset(ids):
        _dlg["error"] = "That parent no longer exists; choose another one."
        return False
    try:
        fields = parse_fields(_dlg["texts"])
        commands.add_belt(state, parent, color=_dlg["color"], **fields)
    except ValueError as err:
        _dlg["error"] = str(err)
        return False
    return True


def draw(state: AppState) -> None:
    """Draw the Add belt modal. Call once per frame from the top level of the GUI."""
    if _dlg["request"]:
        _dlg["request"] = False
        _reset(state)
        imgui.open_popup(POPUP)
    opened, _ = imgui.begin_popup_modal(POPUP, None, imgui.WindowFlags_.always_auto_resize)
    if not opened:
        return
    names = [label for label, _ in _dlg["choices"]]
    if names:
        _, _dlg["row"] = imgui.combo("Parent", min(_dlg["row"], len(names) - 1), names)
    else:
        imgui.text_disabled("No massive body to orbit.")
    for key, label, _, tip in _FIELDS:
        imgui.set_next_item_width(140)
        _, _dlg["texts"][key] = imgui.input_text(label, _dlg["texts"][key])
        if imgui.is_item_hovered():
            imgui.set_tooltip(tip)
    _, rgb = imgui.color_edit3("Colour", list(_dlg["color"]))
    _dlg["color"] = (rgb[0], rgb[1], rgb[2])
    if _dlg["error"]:
        imgui.text_colored(ERROR_COLOR, _dlg["error"])
    if imgui.button("Add") and _add(state):
        imgui.close_current_popup()
    imgui.same_line()
    if imgui.button("Cancel"):
        imgui.close_current_popup()
    imgui.end_popup()
