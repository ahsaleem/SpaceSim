"""Reusable imgui widgets. Draw and forward only; the logic lives in the pure modules."""

from __future__ import annotations

import math
from pathlib import Path

from imgui_bundle import imgui
from imgui_bundle import portable_file_dialogs as pfd

from spacesim.app import orbit_preview as op
from spacesim.app.format import format_distance, format_duration
from spacesim.app.orbit_draft import OrbitDraft
from spacesim.app.orbit_preview import Handle, PreviewView
from spacesim.paths import TEXTURE_DIR

ERROR_COLOR = imgui.ImVec4(1.0, 0.3, 0.3, 1.0)
WARN_COLOR = imgui.ImVec4(1.0, 0.75, 0.3, 1.0)

NO_TEXTURE = "(none)"
BROWSE = "Browse..."
IMAGE_FILTERS = ["Images (*.jpg *.jpeg *.png)", "*.jpg *.jpeg *.png", "All files", "*"]

ZOOM_RANGE = (0.2, 20.0)
CANVAS_HEIGHT = 220.0
_FIELDS = (
    ("a", "Semi-major axis"),
    ("e", "Eccentricity"),
    ("i", "Inclination"),
    ("raan", "RAAN"),
    ("argp", "Arg. of periapsis"),
    ("nu", "True anomaly"),
)
def _col(r: float, g: float, b: float, a: float) -> int:
    """Pack an RGBA colour like IM_COL32 (usable before an imgui context exists)."""
    return sum(int(c * 255) << shift for c, shift in ((r, 0), (g, 8), (b, 16), (a, 24)))


_COL_ORBIT = _col(0.55, 0.75, 1.0, 1.0)
_COL_AXIS = _col(0.5, 0.5, 0.5, 0.6)
_COL_PARENT = _col(0.3, 0.55, 0.9, 1.0)
_COL_PERI = _col(0.4, 1.0, 0.5, 1.0)
_COL_APO = _col(1.0, 0.6, 0.3, 1.0)
_COL_BODY = _col(1.0, 1.0, 1.0, 1.0)
_COL_FRAME = _col(0.4, 0.4, 0.4, 1.0)

# Per-widget UI state, keyed by the caller's ``key``: field text buffers and the grabbed handle.
_state: dict[str, dict] = {}


def _step(draft: OrbitDraft, name: str, sign: int) -> None:
    if name == "a":
        draft.set_a(draft.a * (1.1 if sign > 0 else 0.9))
    elif name == "e":
        draft.set_e(draft.e + 0.01 * sign)
    else:
        draft.set_angle(name, getattr(draft, name) + math.radians(sign))
    draft.error = ""


def _field(draft: OrbitDraft, st: dict, name: str, label: str, key: str) -> bool:
    changed = False
    imgui.text(label)
    imgui.same_line(130)
    if name not in st["editing"] and name not in st["rejected"]:
        st["text"][name] = draft.field_text(name)
    elif name in st["rejected"] and not draft.error:
        st["rejected"].discard(name)  # the draft was edited elsewhere: show its value again
    imgui.set_next_item_width(110)
    _, st["text"][name] = imgui.input_text(f"##{key}{name}", st["text"][name])
    if imgui.is_item_active():
        st["editing"].add(name)
    if imgui.is_item_deactivated_after_edit():
        st["editing"].discard(name)
        if draft.set_field_text(name, st["text"][name]):
            st["rejected"].discard(name)
        else:
            st["rejected"].add(name)  # keep the typed text beside its error
        changed = True
    elif not imgui.is_item_active():
        st["editing"].discard(name)
    for sign, glyph in ((-1, "-"), (1, "+")):
        imgui.same_line()
        if imgui.button(f"{glyph}##{key}{name}{glyph}"):
            _step(draft, name, sign)
            st["editing"].discard(name)
            st["rejected"].discard(name)
            changed = True
    return changed


def _readouts(draft: OrbitDraft) -> None:
    suffix = ""
    if draft.above_isco:
        suffix = " above the innermost stable orbit"
    elif draft.partner_id is not None:
        suffix = " outside the pair"  # measured from the edge of both stars' paths
    imgui.text(
        f"Periapsis altitude{suffix} {format_distance(draft.periapsis_altitude)}"
        f"  ({draft.speed_at_periapsis / 1000:.3f} km/s)"
    )
    imgui.text(
        f"Apoapsis altitude{suffix} {format_distance(draft.apoapsis_altitude)}"
        f"  ({draft.speed_at_apoapsis / 1000:.3f} km/s)"
    )
    imgui.text(f"Period {format_duration(draft.period)}")
    if draft.escapes:
        imgui.text_colored(WARN_COLOR, "Apoapsis is outside the parent's sphere of influence.")
    if draft.error:
        imgui.text_colored(ERROR_COLOR, draft.error)


def _canvas(draft: OrbitDraft, view: PreviewView, st: dict) -> bool:
    width = max(imgui.get_content_region_avail().x, 50.0)
    view.width, view.height = width, CANVAS_HEIGHT
    origin = imgui.get_cursor_screen_pos()
    imgui.invisible_button("##orbit_canvas", (width, CANVAS_HEIGHT))
    hovered = imgui.is_item_hovered()
    if hovered:
        imgui.set_item_key_owner(imgui.Key.mouse_wheel_y)  # zoom the preview, not the panel
    mx, my = imgui.get_mouse_pos().x - origin.x, imgui.get_mouse_pos().y - origin.y

    changed = False
    if hovered:
        wheel = imgui.get_io().mouse_wheel
        if wheel:
            view.zoom = min(max(view.zoom * 1.1**wheel, ZOOM_RANGE[0]), ZOOM_RANGE[1])
    if hovered and imgui.is_mouse_clicked(imgui.MouseButton_.left):
        view.unfreeze()
        st["handle"] = op.hit_handle(draft, view, mx, my)
        view.freeze(draft)
        changed = True  # a press on empty canvas already sets e
        op.drag(draft, view, st["handle"], mx, my)
    elif st["handle"] is not None and imgui.is_mouse_down(imgui.MouseButton_.left):
        op.drag(draft, view, st["handle"], mx, my)
        changed = True
    else:
        st["handle"] = None
        view.unfreeze()
    if changed:
        draft.error = ""

    def at(p) -> imgui.ImVec2:
        return imgui.ImVec2(origin.x + float(p[0]), origin.y + float(p[1]))

    draw = imgui.get_window_draw_list()
    draw.push_clip_rect(origin, imgui.ImVec2(origin.x + width, origin.y + CANVAS_HEIGHT), True)
    draw.add_rect(origin, imgui.ImVec2(origin.x + width, origin.y + CANVAS_HEIGHT), _COL_FRAME)
    focus = op.focus_px(draft, view)
    peri, apo = op.periapsis_px(draft, view), op.apoapsis_px(draft, view)
    body = op.body_px(draft, view)
    draw.add_line(at(peri), at(apo), _COL_AXIS)
    outline = [at(p) for p in op.ellipse_px(draft, view)]
    draw.add_polyline(outline, _COL_ORBIT, 1.5, imgui.ImDrawFlags_.closed.value)
    draw.add_circle_filled(at(focus), op.parent_radius_px(draft, view), _COL_PARENT)
    for pos, col in ((peri, _COL_PERI), (apo, _COL_APO)):
        draw.add_circle_filled(at(pos), 5.0, col)
    draw.add_circle_filled(at(body), 4.0, _COL_BODY)
    if st["handle"] in (Handle.PERIAPSIS, Handle.APOAPSIS, Handle.BODY):
        grabbed = {Handle.PERIAPSIS: peri, Handle.APOAPSIS: apo, Handle.BODY: body}[st["handle"]]
        draw.add_circle(at(grabbed), 8.0, _COL_BODY)
    draw.pop_clip_rect()
    return changed


def orbit_editor(draft: OrbitDraft, view: PreviewView, key: str) -> bool:
    """Six typed element fields, readouts and the draggable 2D preview. True if ``draft`` changed."""
    st = _state.setdefault(key, {"text": {}, "editing": set(), "rejected": set(), "handle": None})
    changed = False
    imgui.push_id(key)
    for name, label in _FIELDS:
        changed |= _field(draft, st, name, label, key)
    _readouts(draft)
    changed |= _canvas(draft, view, st)
    imgui.pop_id()
    return changed


def _texture_files() -> list[str]:
    if not TEXTURE_DIR.is_dir():
        return []
    return sorted(p.name for p in TEXTURE_DIR.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))


def _browse_texture() -> tuple[str | None, str]:
    picked = pfd.open_file("Choose a texture", str(TEXTURE_DIR), IMAGE_FILTERS).result()
    if not picked:
        return None, ""
    path = Path(picked[0])
    if path.parent.resolve() == TEXTURE_DIR.resolve():
        return path.name, ""
    # textures are looked up by bare name in the texture folder only
    return None, f"Copy {path.name} into {TEXTURE_DIR} to use it as a texture"


def texture_picker(current: str | None, label: str = "Texture") -> tuple[str | None, str]:
    """Combo of the texture folder plus Browse... Returns (texture, message); message is a problem."""
    files = _texture_files()
    names = [NO_TEXTURE] + files + [BROWSE]
    row = files.index(current) + 1 if current in files else 0
    changed, row = imgui.combo(label, row, names)
    message = ""
    if changed:
        if names[row] == BROWSE:
            picked, message = _browse_texture()
            current = picked or current
        else:
            current = None if names[row] == NO_TEXTURE else names[row]
    if current:
        imgui.text_disabled(f"File: {current}")  # no thumbnail: GL textures live in the renderer
    return current, message
