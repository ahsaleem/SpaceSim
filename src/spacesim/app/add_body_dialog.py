"""The Add body modal: kind presets, parent, orbit editor or free placement, appearance."""

from __future__ import annotations

from imgui_bundle import imgui

from spacesim.app import commands
from spacesim.app.add_body import (
    MASS_UNITS,
    RADIUS_UNITS,
    AddBodyDraft,
    FieldErrors,
    display_units,
    parse_amount,
    parse_day_length,
    parse_vector,
)
from spacesim.app.orbit_preview import PreviewView
from spacesim.app.state import AppState
from spacesim.app.widgets import ERROR_COLOR, orbit_editor, texture_picker
from spacesim.core.bodies import BodyKind
from spacesim.render.renderer import Ghost

POPUP = "Add body"
NO_PARENT = "None (place freely)"
PREVIEW_SIZE = (360.0, 220.0)

_KINDS = list(BodyKind)
_dlg: dict = {"request": False, "parent_id": None, "draft": None}


def request_open(state: AppState, parent_id: int | None = None) -> None:
    """Ask for the dialog to open (it opens from draw, in its own ID scope).

    parent_id preselects the parent (it is ignored if that body is gone or not massive).
    """
    _dlg["request"] = True
    _dlg["parent_id"] = parent_id


def _fmt(value: float) -> str:
    return f"{value:.10g}"


def _init_fields(draft: AddBodyDraft) -> None:
    f = _dlg
    f["mass_unit"], f["radius_unit"] = display_units(draft.kind)
    _refresh_text(draft)
    f["pos"] = [_fmt(x / 1e3) for x in draft.free_pos]
    f["vel"] = [_fmt(x / 1e3) for x in draft.free_vel]
    f["error"] = ""
    f["field_errors"] = FieldErrors()
    f["day_text"] = _fmt(draft.rotation_period / 86400.0)
    f["free_error"] = ""


def _refresh_text(draft: AddBodyDraft) -> None:
    _dlg["mass_text"] = _fmt(draft.mass / MASS_UNITS[_dlg["mass_unit"]])
    _dlg["radius_text"] = _fmt(draft.radius / RADIUS_UNITS[_dlg["radius_unit"]])


def _amount_field(
    label: str, text_key: str, unit_key: str, units: dict, si: str
) -> tuple[float | None, bool]:
    """A typed number plus unit combo; returns (new SI value if it parsed, unit switched)."""
    result = None
    imgui.set_next_item_width(140)
    changed, _dlg[text_key] = imgui.input_text(f"##{label}", _dlg[text_key])
    if changed:
        try:
            result = parse_amount(_dlg[text_key], units, _dlg[unit_key], si)
            _dlg["field_errors"].set(label, "")
        except ValueError as err:
            _dlg["field_errors"].set(label, f"{label}: {err}")
    imgui.same_line()
    names = list(units)
    imgui.set_next_item_width(120)
    chosen, row = imgui.combo(f"{label}##unit", names.index(_dlg[unit_key]), names)
    if chosen:
        _dlg[unit_key] = names[row]
        _dlg["field_errors"].set(label, "")  # the text is rebuilt from the SI value
        return None, True  # caller refreshes the text from the SI value
    return result, False


def _kind_section(state: AppState, draft: AddBodyDraft) -> None:
    changed, row = imgui.combo("Kind", _KINDS.index(draft.kind), [str(k) for k in _KINDS])
    if changed:
        draft.set_kind(state, _KINDS[row])
        _init_fields(draft)
    _, draft.name = imgui.input_text("Name", draft.name)

    imgui.text("Mass")
    imgui.same_line(90)
    got, switched = _amount_field("Mass", "mass_text", "mass_unit", MASS_UNITS, "kg")
    if switched:
        _refresh_text(draft)
    elif got is not None:
        draft.mass = got
        draft.refresh_orbit(state)
    imgui.text("Radius")
    imgui.same_line(90)
    got, switched = _amount_field("Radius", "radius_text", "radius_unit", RADIUS_UNITS, "m")
    if switched:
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
    for label, key in (("Position (km, AU ok)", "pos"), ("Velocity (km/s, m/s ok)", "vel")):
        imgui.text(label)
        for axis in range(3):
            imgui.set_next_item_width(110)
            if axis:
                imgui.same_line()
            _, _dlg[key][axis] = imgui.input_text(f"##{key}{axis}", _dlg[key][axis])
    try:
        draft.free_pos[:] = parse_vector(_dlg["pos"], "km")
        draft.free_vel[:] = parse_vector(_dlg["vel"], "km/s")
        _dlg["free_error"] = ""
    except ValueError as err:
        _dlg["free_error"] = f"Position/velocity: {err}"


def _appearance_section(draft: AddBodyDraft) -> None:
    if imgui.collapsing_header("Appearance", imgui.TreeNodeFlags_.default_open):
        _, rgb = imgui.color_edit3("Colour", list(draft.color))
        draft.color = (rgb[0], rgb[1], rgb[2])
        texture, message = texture_picker(draft.texture)
        if message or texture != draft.texture:
            _dlg["error"] = message
        draft.texture = texture
        imgui.set_next_item_width(140)
        changed, _dlg["day_text"] = imgui.input_text("Day length (days, 0 = no spin)", _dlg["day_text"])
        if changed:
            try:
                draft.rotation_period = parse_day_length(_dlg["day_text"])
                _dlg["field_errors"].set("Day", "")
            except ValueError as err:
                _dlg["field_errors"].set("Day", str(err))
        if imgui.is_item_hovered():
            imgui.set_tooltip("Days, or with a unit such as 24 h or 3600 s")


def _sync_ghost(state: AppState, draft: AddBodyDraft) -> None:
    world = state.scenario.simulation.world
    if draft.orbit is not None and draft.orbit.is_valid_in(world):
        state.ghost = Ghost(draft.orbit.parent_id, draft.orbit.elements())
    else:
        state.ghost = None


def _add(state: AppState, draft: AddBodyDraft) -> bool:
    problem = draft.validate(state) or _dlg["field_errors"].first()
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
        wanted = _dlg["parent_id"]
        bodies = state.scenario.simulation.world.bodies
        if wanted is not None and any(b.id == wanted and b.is_massive for b in bodies):
            draft.set_parent(state, wanted)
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
    if draft.ensure_parent(state):  # the parent was absorbed or removed while the dialog was open
        _dlg["error"] = "The parent no longer exists; choose another one."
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
    for message in (*_dlg["field_errors"].errors.values(), _dlg["error"]):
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
