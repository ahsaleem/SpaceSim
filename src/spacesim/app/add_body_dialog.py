"""The Add body modal: kind presets, parent, orbit editor or free placement, appearance."""

from __future__ import annotations

from pathlib import Path

from imgui_bundle import imgui
from imgui_bundle import portable_file_dialogs as pfd

from spacesim.app import commands
from spacesim.app.add_body import (
    MASS_UNITS,
    RADIUS_UNITS,
    AddBodyDraft,
    parse_amount,
)
from spacesim.app.orbit_preview import PreviewView
from spacesim.app.state import AppState
from spacesim.app.widgets import ERROR_COLOR, orbit_editor
from spacesim.core.bodies import BodyKind
from spacesim.core.units import parse_quantity
from spacesim.paths import TEXTURE_DIR
from spacesim.render.renderer import Ghost

POPUP = "Add body"
NO_PARENT = "None (place freely)"
NO_TEXTURE = "(none)"
BROWSE = "Browse..."
IMAGE_FILTERS = ["Images (*.jpg *.jpeg *.png)", "*.jpg *.jpeg *.png", "All files", "*"]
PREVIEW_SIZE = (360.0, 220.0)

_KINDS = list(BodyKind)
_dlg: dict = {"request": False, "draft": None}


def request_open(state: AppState) -> None:
    """Ask for the dialog to open (it opens from draw, in its own ID scope)."""
    _dlg["request"] = True


def _fmt(value: float) -> str:
    return f"{value:.10g}"


def _init_fields(draft: AddBodyDraft) -> None:
    f = _dlg
    f["mass_unit"] = "Earth masses" if draft.mass >= 1e22 else "kg"
    f["radius_unit"] = "km" if draft.radius >= 1e3 else "m"
    _refresh_text(draft)
    f["pos"] = [_fmt(x / 1e3) for x in draft.free_pos]
    f["vel"] = [_fmt(x / 1e3) for x in draft.free_vel]
    f["error"] = ""
    f["field_error"] = ""
    f["free_error"] = ""


def _refresh_text(draft: AddBodyDraft) -> None:
    _dlg["mass_text"] = _fmt(draft.mass / MASS_UNITS[_dlg["mass_unit"]])
    _dlg["radius_text"] = _fmt(draft.radius / RADIUS_UNITS[_dlg["radius_unit"]])


def _texture_files() -> list[str]:
    if not TEXTURE_DIR.is_dir():
        return []
    return sorted(p.name for p in TEXTURE_DIR.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))


def _amount_field(label: str, text_key: str, unit_key: str, units: dict, si: str) -> float | None:
    """A typed number plus unit combo; returns the new SI value when it parsed and changed."""
    result = None
    imgui.set_next_item_width(140)
    changed, _dlg[text_key] = imgui.input_text(f"##{label}", _dlg[text_key])
    if changed:
        try:
            result = parse_amount(_dlg[text_key], units, _dlg[unit_key], si)
            _dlg["field_error"] = ""
        except ValueError as err:
            _dlg["field_error"] = f"{label}: {err}"
    imgui.same_line()
    names = list(units)
    imgui.set_next_item_width(120)
    chosen, row = imgui.combo(f"{label}##unit", names.index(_dlg[unit_key]), names)
    if chosen:
        _dlg[unit_key] = names[row]
        return -1.0  # unit switch: caller refreshes the text from the SI value
    return result


def _kind_section(state: AppState, draft: AddBodyDraft) -> None:
    changed, row = imgui.combo("Kind", _KINDS.index(draft.kind), [str(k) for k in _KINDS])
    if changed:
        draft.set_kind(state, _KINDS[row])
        _init_fields(draft)
    _, draft.name = imgui.input_text("Name", draft.name)

    imgui.text("Mass")
    imgui.same_line(90)
    got = _amount_field("Mass", "mass_text", "mass_unit", MASS_UNITS, "kg")
    if got == -1.0:
        _refresh_text(draft)
    elif got is not None:
        draft.mass = got
        draft.refresh_orbit(state)
    imgui.text("Radius")
    imgui.same_line(90)
    got = _amount_field("Radius", "radius_text", "radius_unit", RADIUS_UNITS, "m")
    if got == -1.0:
        _refresh_text(draft)
    elif got is not None:
        draft.radius = got
    if draft.kind is BodyKind.BLACK_HOLE and draft.radius == 0:
        imgui.text_disabled("Radius 0 uses the Schwarzschild radius.")


def _parent_section(state: AppState, draft: AddBodyDraft) -> None:
    world = state.scenario.simulation.world
    massive = [b for b in world.bodies if b.is_massive]
    names = [NO_PARENT] + [b.name for b in massive]
    row = 0
    for k, b in enumerate(massive):
        if b.id == draft.parent_id:
            row = k + 1
    changed, row = imgui.combo("Parent", row, names)
    if changed:
        draft.set_parent(state, massive[row - 1].id if row > 0 else None)


def _free_section(draft: AddBodyDraft) -> None:
    imgui.text_disabled("Offset from the camera target (or the origin with no target).")
    for label, key in (("Position (km, AU ok)", "pos"), ("Velocity (km/s)", "vel")):
        imgui.text(label)
        for axis in range(3):
            imgui.set_next_item_width(110)
            if axis:
                imgui.same_line()
            _, _dlg[key][axis] = imgui.input_text(f"##{key}{axis}", _dlg[key][axis])
    try:
        draft.free_pos[:] = [parse_quantity(t, "km") for t in _dlg["pos"]]
        draft.free_vel[:] = [float(t) * 1e3 for t in _dlg["vel"]]
        _dlg["free_error"] = ""
    except ValueError as err:
        _dlg["free_error"] = f"Position/velocity: {err}"


def _browse_texture(draft: AddBodyDraft) -> None:
    picked = pfd.open_file("Choose a texture", str(TEXTURE_DIR), IMAGE_FILTERS).result()
    if not picked:
        return
    path = Path(picked[0])
    if path.parent.resolve() == TEXTURE_DIR.resolve():
        draft.texture = path.name
        _dlg["error"] = ""
    else:
        # textures are looked up by bare name in the texture folder only
        _dlg["error"] = f"Copy {path.name} into {TEXTURE_DIR} to use it as a texture"


def _appearance_section(draft: AddBodyDraft) -> None:
    if imgui.collapsing_header("Appearance", imgui.TreeNodeFlags_.default_open):
        _, rgb = imgui.color_edit3("Colour", list(draft.color))
        draft.color = (rgb[0], rgb[1], rgb[2])
        files = _texture_files()
        names = [NO_TEXTURE] + files + [BROWSE]
        row = files.index(draft.texture) + 1 if draft.texture in files else 0
        changed, row = imgui.combo("Texture", row, names)
        if changed:
            if names[row] == BROWSE:
                _browse_texture(draft)
            else:
                draft.texture = None if names[row] == NO_TEXTURE else names[row]
        if draft.texture:
            imgui.text_disabled(f"File: {draft.texture}")  # no thumbnail: GL textures live in the renderer
        days = draft.rotation_period / 86400.0
        imgui.set_next_item_width(140)
        changed, days = imgui.input_double("Day length (days, 0 = no spin)", days, 0.0, 0.0, "%.6g")
        if changed:
            draft.rotation_period = max(0.0, days) * 86400.0


def _sync_ghost(state: AppState, draft: AddBodyDraft) -> None:
    world = state.scenario.simulation.world
    if draft.orbit is not None and draft.orbit.is_valid_in(world):
        state.ghost = Ghost(draft.orbit.parent_id, draft.orbit.elements())
    else:
        state.ghost = None


def _add(state: AppState, draft: AddBodyDraft) -> bool:
    problem = draft.validate(state) or _dlg["field_error"]
    if not problem and draft.parent_id is None:
        problem = _dlg["free_error"]
    if problem:
        _dlg["error"] = problem
        return False
    body = draft.build_body()
    if draft.parent_id is not None:
        commands.add_body(state, body, draft.parent_id, draft.orbit.elements())
    else:
        commands.add_body_free(state, body, draft.free_pos, draft.free_vel)
    return True


def draw(state: AppState) -> None:
    """Draw the Add body modal. Call once per frame from the top level of the GUI."""
    if _dlg["request"]:
        _dlg["request"] = False
        draft = AddBodyDraft.new(state, BodyKind.PLANET)
        _dlg.update(draft=draft, view=PreviewView(*PREVIEW_SIZE))
        _init_fields(draft)
        imgui.open_popup(POPUP)
    opened, _ = imgui.begin_popup_modal(POPUP, None, imgui.WindowFlags_.always_auto_resize)
    if not opened:
        if _dlg["draft"] is not None:
            _dlg["draft"] = None
            state.ghost = None
        return
    draft: AddBodyDraft = _dlg["draft"]
    _kind_section(state, draft)
    imgui.separator()
    _parent_section(state, draft)
    if draft.parent_id is not None and draft.orbit is not None:
        orbit_editor(draft.orbit, _dlg["view"], "add_body")
    else:
        _free_section(draft)
    imgui.separator()
    _appearance_section(draft)
    _sync_ghost(state, draft)
    for message in (_dlg["field_error"], _dlg["error"]):
        if message:
            imgui.text_colored(ERROR_COLOR, message)
    close = False
    if imgui.button("Add"):
        close = _add(state, draft)
    imgui.same_line()
    if imgui.button("Cancel"):
        close = True
    if close:
        _dlg["draft"] = None
        state.ghost = None
        imgui.close_current_popup()
    imgui.end_popup()
