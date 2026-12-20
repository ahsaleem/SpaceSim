"""Panels: Bodies, Inspector, Events, the time toolbar, and the status bar."""

from __future__ import annotations

import math

import numpy as np
from imgui_bundle import hello_imgui, imgui

from spacesim.app import add_body_dialog, belt_dialog, commands, dialogs, session, tle_dialog
from spacesim.app.add_body import parse_day_length, parse_physics_value
from spacesim.app.engine_panel import engine_section
from spacesim.app.format import (
    format_distance,
    format_duration,
    format_mass,
    format_speed,
    sim_clock,
    warp_label,
)
from spacesim.app.hierarchy_view import (
    Node,
    around_text,
    belts_by_anchor,
    chunk_children,
    remove_message,
    tree,
)
from spacesim.app.orbit_preview import PreviewView
from spacesim.app.settings import (
    AMBIENT_RANGE,
    INTENSITY_RANGE,
    MIN_PX_RANGE,
    TRAIL_LENGTH_RANGE,
    parse_intensity_percent,
)
from spacesim.app.state import AppState, Pending
from spacesim.app.widgets import ERROR_COLOR, orbit_editor, texture_picker
from spacesim.core.belts import MAX_BELT_COUNT, MAX_BELT_E, Belt
from spacesim.core.bodies import TEST_PARTICLE_KINDS, Body, BodyKind, Rings
from spacesim.core.hierarchy import orbit_reference, osculating_elements
from spacesim.core.units import parse_quantity
from spacesim.core.world import World
from spacesim.render.lighting import COLOR_TEMPERATURES, LightMode
from spacesim.render.trails import Trails

TOOLBAR_SLIDER_WIDTH = 220.0
WARP_LIMITED_COLOR = imgui.ImVec4(1.0, 0.3, 0.3, 1.0)

LIGHTING_WINDOW = "Lighting & display"
LIGHT_MODE_LABELS = {
    LightMode.STARS: "Stars",
    LightMode.HEADLIGHT: "Camera headlight",
    LightMode.FIXED: "Fixed direction",
}

_remove_request: dict = {"body_id": None, "belt_id": None}


def request_remove(body_id: int) -> None:
    """Ask for the Remove confirmation (it opens from draw_remove_dialog, in its own ID scope)."""
    _remove_request["body_id"] = body_id


def request_remove_belt(belt_id: int) -> None:
    """Ask for the Remove confirmation for a belt (drawn by draw_remove_dialog, like a body's)."""
    _remove_request["belt_id"] = belt_id


def _edit_body(state: AppState, body_id: int) -> None:
    commands.select(state, body_id)
    commands.begin_edit(state, body_id)


def _body_actions(state: AppState, body_id: int) -> None:
    """Focus / Edit... / Remove... - shared by the Bodies menu and the tree context menu."""
    if imgui.menu_item("Focus", "", False)[0]:
        commands.focus(state, body_id)
    if imgui.menu_item("Edit...", "", False)[0]:
        _edit_body(state, body_id)
    if imgui.menu_item("Remove...", "", False)[0]:
        request_remove(body_id)


def belt_label(belt: Belt) -> str:
    return f"{belt.name} (belt, {belt.count} rocks)"


def _tree_belts(state: AppState, belts: list[Belt]) -> None:
    for belt in belts:
        flags = imgui.TreeNodeFlags_.leaf | imgui.TreeNodeFlags_.span_avail_width
        if belt.id == state.selected_belt:
            flags |= imgui.TreeNodeFlags_.selected
        imgui.push_id(f"belt{belt.id}")
        if imgui.tree_node_ex(belt_label(belt), flags):
            imgui.tree_pop()
        if imgui.is_item_clicked():
            commands.select_belt(state, belt.id)
        imgui.pop_id()


def _tree_node(state: AppState, world: World, node: Node, belts: dict[int, list[Belt]]) -> None:
    body = world.get(node.body_id)
    flags = (
        imgui.TreeNodeFlags_.open_on_arrow
        | imgui.TreeNodeFlags_.default_open
        | imgui.TreeNodeFlags_.span_avail_width
    )
    if not node.children and not belts.get(node.body_id):
        flags |= imgui.TreeNodeFlags_.leaf
    if node.body_id == state.selected_id:
        flags |= imgui.TreeNodeFlags_.selected
    imgui.push_id(node.body_id)
    is_open = imgui.tree_node_ex(f"{body.name}  ({body.kind})", flags)
    if imgui.is_item_clicked() and not imgui.is_item_toggled_open():
        commands.select(state, node.body_id)
    if imgui.is_item_hovered() and imgui.is_mouse_double_clicked(imgui.MouseButton_.left):
        commands.focus(state, node.body_id)
    if imgui.begin_popup_context_item("##body_context"):
        _body_actions(state, node.body_id)
        if imgui.menu_item("Add body here...", "", False)[0]:
            add_body_dialog.request_open(state, node.body_id)
        imgui.end_popup()
    if is_open:
        for group, kids in chunk_children(node.children):
            if not group:
                for kid in kids:
                    _tree_node(state, world, kid, belts)
            else:
                imgui.push_id(kids[0].body_id)
                if imgui.tree_node(group):
                    for kid in kids:
                        _tree_node(state, world, kid, belts)
                    imgui.tree_pop()
                imgui.pop_id()
        _tree_belts(state, belts.get(node.body_id, []))
        imgui.tree_pop()
    imgui.pop_id()


def bodies_panel(state: AppState) -> None:
    world = state.scenario.simulation.world
    imgui.text_disabled(state.scenario.name)
    belts = belts_by_anchor(world)
    for root in tree(world):
        _tree_node(state, world, root, belts)


def _row(label: str, value: str) -> None:
    imgui.text_disabled(label)
    imgui.same_line(_FIELD_COLUMN + 30)
    imgui.text(value)


_FIELD_COLUMN = 110
_PREVIEW_SIZE = (360.0, 220.0)
_REMOVE_POPUP = "Remove body?"
_REMOVE_BELT_POPUP = "Remove belt?"
OPEN_ORBIT_NOTE = "Open orbit - edit by burns or scenario file"
_preview_view = PreviewView(*_PREVIEW_SIZE)


def _overview(state: AppState, body: Body) -> None:
    world = state.scenario.simulation.world
    imgui.text(body.name)
    _row("Kind", str(body.kind))
    _row("Mass", format_mass(body.mass))
    _row("Radius", format_distance(body.radius))
    live = {b.id for b in world.bodies}
    if body.parent_id is None or body.parent_id not in live:
        _row("Parent", "none")
        return
    parent = world.get(body.parent_id)
    i, j = world.index_of(body.id), world.index_of(parent.id)
    _row("Parent", parent.name)
    _row("Distance", format_distance(float(np.linalg.norm(world.pos[i] - world.pos[j]))))
    _row("Speed", format_speed(float(np.linalg.norm(world.vel[i] - world.vel[j]))))


def _orbit_readout(state: AppState, body: Body) -> None:
    world = state.scenario.simulation.world
    osc = osculating_elements(world, body.id)
    if osc is None:
        imgui.text_disabled("Not orbiting anything.")
        return
    primary_id, el = osc
    mu = orbit_reference(world, body.id)[2]
    _row("Around", around_text(world, body.id, primary_id))
    if not el.is_open:
        _row("Semi-major axis", format_distance(el.a))
    _row("Eccentricity", f"{el.e:.4f}")
    _row("Inclination", f"{math.degrees(el.i):.2f} deg")
    _row("Period", "escape" if el.is_open else format_duration(el.period(mu)))
    _row("Periapsis", format_distance(el.periapsis))
    _row("Apoapsis", "inf" if el.is_open else format_distance(el.apoapsis))
    if el.is_open:
        imgui.text_wrapped(OPEN_ORBIT_NOTE)


def _edit_section(state: AppState, body: Body) -> None:
    draft = state.edit
    imgui.text_disabled(f"Editing the orbit around {commands.edit_frame_name(state, body.id)}")
    orbit_editor(draft, _preview_view, "inspector")
    commands.sync_ghost(state)  # every frame: cheap, and the draft may have changed
    if imgui.button("Apply"):
        try:
            commands.apply_elements(state, body.id, draft.elements())
            commands.end_edit(state)
        except ValueError as err:
            draft.error = str(err)
    imgui.same_line()
    if imgui.button("Cancel"):
        commands.end_edit(state)


def _orbit_section(state: AppState, body: Body) -> None:
    if not imgui.collapsing_header("Orbit", imgui.TreeNodeFlags_.default_open):
        return
    if state.edit is not None and state.edit.body_id == body.id:
        _edit_section(state, body)
        return
    _orbit_readout(state, body)
    el = commands.parent_elements(state, body.id)
    if el is None:
        return
    if el.is_open:
        imgui.text_disabled(OPEN_ORBIT_NOTE)
    elif imgui.button("Edit orbit"):
        commands.begin_edit(state, body.id)


_texture_note: dict = {"body_id": None, "message": ""}


def remember_texture_message(body_id: int, texture_changed: bool, message: str) -> str:
    """Keep a texture-pick message across frames until the next pick or a selection change."""
    if message:
        _texture_note.update(body_id=body_id, message=message)
    elif texture_changed or _texture_note["body_id"] != body_id:
        _texture_note.update(body_id=body_id, message="")
    return _texture_note["message"]


_day_edit: dict = {"body_id": None, "text": None, "error": ""}


def _day_length_field(state: AppState, body: Body) -> None:
    """Day length as typed text (days, or with a unit), committed on Enter or focus loss."""
    if _day_edit["body_id"] != body.id:
        _day_edit.update(body_id=body.id, text=None, error="")
    shown = _day_edit["text"] if _day_edit["text"] is not None else f"{body.rotation_period / 86400.0:.10g}"
    imgui.set_next_item_width(100)
    entered, text = imgui.input_text(
        "Day length (days)", shown, imgui.InputTextFlags_.enter_returns_true
    )
    if imgui.is_item_active():
        _day_edit["text"] = text
    if entered or imgui.is_item_deactivated_after_edit():
        try:
            commands.set_appearance(state, body.id, rotation_period=parse_day_length(text))
            _day_edit["error"] = ""
        except ValueError as err:
            _day_edit["error"] = str(err)
        _day_edit["text"] = None
    if imgui.is_item_hovered():
        imgui.set_tooltip("Days, or with a unit such as 24 h. 0 = does not spin")
    if _day_edit["error"]:
        imgui.text_colored(ERROR_COLOR, _day_edit["error"])


_physics_edit: dict = {"body_id": None, "field": None, "text": None, "error": ""}


def _physics_text_field(state: AppState, body: Body, field: str, label: str, value: float, tip: str) -> None:
    """A Physics number field, committed on Enter or focus loss; errors show inline."""
    if _physics_edit["body_id"] != body.id:
        _physics_edit.update(body_id=body.id, field=None, text=None, error="")
    editing = _physics_edit["field"] == field and _physics_edit["text"] is not None
    shown = _physics_edit["text"] if editing else f"{value:.6g}"
    imgui.set_next_item_width(100)
    entered, text = imgui.input_text(label, shown, imgui.InputTextFlags_.enter_returns_true)
    if imgui.is_item_active():
        _physics_edit.update(field=field, text=text)
    if entered or imgui.is_item_deactivated_after_edit():
        try:
            commands.set_physics(state, body.id, **{field: parse_physics_value(field, text)})
            _physics_edit["error"] = ""
        except ValueError as err:
            _physics_edit["error"] = str(err)
        _physics_edit.update(field=None, text=None)
    if imgui.is_item_hovered():
        imgui.set_tooltip(tip)
    if _physics_edit["field"] in (None, field) and _physics_edit["error"]:
        imgui.text_colored(ERROR_COLOR, _physics_edit["error"])


def _physics_section(state: AppState, body: Body) -> None:
    is_particle = body.kind in TEST_PARTICLE_KINDS
    if not is_particle and body.kind is BodyKind.BLACK_HOLE:
        return
    if not imgui.collapsing_header("Physics", imgui.TreeNodeFlags_.default_open):
        return
    if is_particle:
        _physics_text_field(
            state, body, "drag", "Drag (Cd*A/m)", body.drag,
            "Ballistic coefficient in m^2/kg. 0 = no drag. Only felt near a planet with an atmosphere",
        )
        return
    _physics_text_field(
        state, body, "j2", "J2", body.j2,
        "Oblateness coefficient (Earth 0.00108263). 0 = perfectly round",
    )
    changed, on = imgui.checkbox("Atmosphere", body.atmosphere)
    if changed:
        commands.set_physics(state, body.id, atmosphere=on)


def _appearance_section(state: AppState, body: Body) -> None:
    if not imgui.collapsing_header("Appearance", imgui.TreeNodeFlags_.default_open):
        return
    changed, rgb = imgui.color_edit3("Colour", list(body.color))
    if changed:
        commands.set_appearance(state, body.id, color=(rgb[0], rgb[1], rgb[2]))
    texture, message = texture_picker(body.texture)
    if texture != body.texture:
        commands.set_appearance(state, body.id, texture=texture or "")
    texture_note = remember_texture_message(body.id, texture != body.texture, message)
    if texture_note:
        imgui.text_colored(ERROR_COLOR, texture_note)
    _day_length_field(state, body)
    changed, emits = imgui.checkbox("Emits light", body.emits_light)
    if changed:
        commands.set_appearance(state, body.id, emits_light=emits)


def draw_remove_dialog(state: AppState) -> None:
    """The Remove confirmation modals (body and belt). Call once per frame from the GUI's top level."""
    world = state.scenario.simulation.world
    body_id = _remove_request["body_id"]
    if body_id is not None:
        _remove_request["body_id"] = None
        if any(b.id == body_id for b in world.bodies):
            _remove_request["target"] = body_id
            imgui.open_popup(_REMOVE_POPUP)
    opened, _ = imgui.begin_popup_modal(_REMOVE_POPUP, None, imgui.WindowFlags_.always_auto_resize)
    if opened:
        target = _remove_request.get("target")
        if target is None or not any(b.id == target for b in world.bodies):
            imgui.close_current_popup()  # the body vanished (collision) while the modal was open
        else:
            imgui.text(remove_message(world, target))
            _confirm_buttons(lambda: commands.remove_body(state, target))
        imgui.end_popup()
    _draw_remove_belt_dialog(state)


def _confirm_buttons(remove) -> None:
    if imgui.button("Remove"):
        remove()
        imgui.close_current_popup()
    imgui.same_line()
    if imgui.button("Cancel"):
        imgui.close_current_popup()


def _draw_remove_belt_dialog(state: AppState) -> None:
    world = state.scenario.simulation.world
    belt_id = _remove_request["belt_id"]
    if belt_id is not None:
        _remove_request["belt_id"] = None
        if any(b.id == belt_id for b in world.belts):
            _remove_request["belt_target"] = belt_id
            imgui.open_popup(_REMOVE_BELT_POPUP)
    opened, _ = imgui.begin_popup_modal(_REMOVE_BELT_POPUP, None, imgui.WindowFlags_.always_auto_resize)
    if not opened:
        return
    target = _remove_request.get("belt_target")
    belt = next((b for b in world.belts if b.id == target), None)
    if belt is None:
        imgui.close_current_popup()  # the belt went with its parent while the modal was open
    else:
        imgui.text(f"Remove {belt.name} ({belt.count:,} rocks)?")
        _confirm_buttons(lambda: commands.remove_belt(state, belt.id))
    imgui.end_popup()


_belt_edit: dict = {"texts": {}, "key": None, "error": ""}  # texts: typed text per field key


def _edit_text(key: tuple, shown: str) -> str:
    """The text to show for a field: what is being typed in it, else its current value."""
    texts = _belt_edit["texts"]
    for other in [k for k in texts if k[:2] != key[:2]]:
        del texts[other]  # another belt or body: drop stale edits
    if _belt_edit["key"] is not None and _belt_edit["key"][:2] != key[:2]:
        _belt_edit.update(key=None, error="")
    return texts.get(key, shown)


def _edit_record(key: tuple, text: str) -> None:
    _belt_edit["texts"][key] = text


def _edit_finish(key: tuple, text: str, commit) -> None:
    """Commit `text` (the widget's own text) for this field only; other fields' edits stay."""
    _belt_edit["texts"].pop(key, None)
    try:
        commit(text)
        _belt_edit.update(key=key, error="")
    except ValueError as err:
        _belt_edit.update(key=key, error=str(err))


def _typed_field(key: tuple, label: str, shown: str, tip: str, commit) -> None:
    """A text field committed on Enter or focus loss by commit(text); a ValueError shows inline."""
    imgui.set_next_item_width(140)
    entered, text = imgui.input_text(label, _edit_text(key, shown),
                                     imgui.InputTextFlags_.enter_returns_true)
    if imgui.is_item_active():
        _edit_record(key, text)
    if entered or imgui.is_item_deactivated_after_edit():
        _edit_finish(key, text, commit)
    if imgui.is_item_hovered():
        imgui.set_tooltip(tip)


_colour_drag: dict = {"key": None, "rgb": None}


def _colour_field(key: tuple, label: str, current, commit) -> None:
    """A colour picker that keeps the dragged colour locally and commits once on release."""
    live = _colour_drag["rgb"] if _colour_drag["key"] == key else list(current)
    changed, rgb = imgui.color_edit3(label, live)
    if changed:
        _colour_drag.update(key=key, rgb=list(rgb))
    if imgui.is_item_deactivated_after_edit() and _colour_drag["key"] == key:
        picked = _colour_drag["rgb"]
        _colour_drag.update(key=None, rgb=None)
        commit((picked[0], picked[1], picked[2]))


def _field_error(key_prefix: tuple) -> None:
    if _belt_edit["key"] is not None and _belt_edit["key"][:2] == key_prefix and _belt_edit["error"]:
        imgui.text_colored(ERROR_COLOR, _belt_edit["error"])


def _belt_number(state: AppState, belt: Belt, field: str, label: str, shown: str, tip: str, parse) -> None:
    _typed_field(
        ("belt", belt.id, field), label, shown, tip,
        lambda text: commands.edit_belt(state, belt.id, **{field: parse(text)}),
    )


def _parse_angle(text: str) -> float:
    return parse_quantity(text, "deg")


def belt_section(state: AppState, belt: Belt) -> None:
    world = state.scenario.simulation.world
    imgui.text(belt.name)
    parents = " + ".join(world.get(i).name for i in belt.parent_ids if i in {b.id for b in world.bodies})
    _row("Parent", parents or "none")
    _typed_field(
        ("belt", belt.id, "name"), "Name", belt.name, "Shown in the Bodies menu and the log",
        lambda text: commands.edit_belt(state, belt.id, name=text),
    )
    _belt_number(state, belt, "inner", "Inner radius", belt_dialog.distance_text(belt.inner),
                 "e.g. 2.2 AU or 400000 km", lambda t: parse_quantity(t, "AU"))
    _belt_number(state, belt, "outer", "Outer radius", belt_dialog.distance_text(belt.outer),
                 "Must be larger than the inner radius", lambda t: parse_quantity(t, "AU"))
    _belt_number(state, belt, "count", "Rocks", str(belt.count), f"1 to {MAX_BELT_COUNT:,}",
                 lambda t: int(t.replace(",", "")))
    _belt_number(state, belt, "max_e", "Max eccentricity", f"{belt.max_e:.4g}", f"0 to {MAX_BELT_E}", float)
    _belt_number(state, belt, "tilt", "Tilt (deg)", f"{math.degrees(belt.tilt):.4g}",
                 "Tilt of the mean plane, 0 to 180", _parse_angle)
    _belt_number(state, belt, "spread", "Spread (deg)", f"{math.degrees(belt.spread):.4g}",
                 "1-sigma inclination scatter, 0 to 90", _parse_angle)
    _field_error(("belt", belt.id))
    _colour_field(("belt", belt.id, "color"), "Colour", belt.color,
                  lambda rgb: commands.edit_belt(state, belt.id, color=rgb))
    imgui.separator()
    if imgui.button("Remove belt..."):
        request_remove_belt(belt.id)


def _rings_section(state: AppState, body: Body) -> None:
    if body.kind is not BodyKind.PLANET:
        return
    if not imgui.collapsing_header("Rings", imgui.TreeNodeFlags_.default_open):
        return
    rings = body.rings
    if rings is None:
        if imgui.button("Add rings"):
            _try_set_rings(state, body, Rings(1.5 * body.radius, 2.5 * body.radius))
        _field_error(("rings", body.id))
        return
    _typed_field(
        ("rings", body.id, "inner"), "Inner radius", belt_dialog.distance_text(rings.inner),
        "From the planet's centre; not inside the planet",
        lambda t: commands.set_rings(
            state, body.id, Rings(parse_quantity(t, "km"), rings.outer, rings.color, rings.opacity)),
    )
    _typed_field(
        ("rings", body.id, "outer"), "Outer radius", belt_dialog.distance_text(rings.outer),
        "Must be larger than the inner radius",
        lambda t: commands.set_rings(
            state, body.id, Rings(rings.inner, parse_quantity(t, "km"), rings.color, rings.opacity)),
    )
    changed, opacity = imgui.slider_float("Opacity", rings.opacity, 0.0, 1.0, "%.2f",
                                          imgui.SliderFlags_.always_clamp)
    if changed:
        commands.set_rings(state, body.id, Rings(rings.inner, rings.outer, rings.color, opacity))
    _colour_field(("rings", body.id, "color"), "Ring colour", rings.color,
                  lambda rgb: commands.set_rings(state, body.id, Rings(rings.inner, rings.outer, rgb, rings.opacity)))
    _field_error(("rings", body.id))
    if imgui.button("Remove rings"):
        commands.set_rings(state, body.id, None)


def _try_set_rings(state: AppState, body: Body, rings: Rings) -> None:
    try:
        commands.set_rings(state, body.id, rings)
        _belt_edit.update(key=None, error="")
    except ValueError as err:
        _belt_edit.update(key=("rings", body.id, "add"), error=str(err))


def _comet_section(state: AppState, body: Body) -> None:
    if body.kind not in TEST_PARTICLE_KINDS:
        return
    changed, on = imgui.checkbox("Comet", body.comet)
    if changed:
        commands.set_comet(state, body.id, on)
    if imgui.is_item_hovered():
        imgui.set_tooltip("Draws an ion and dust tail pointing away from the nearest star")


def inspector_panel(state: AppState) -> None:
    world = state.scenario.simulation.world
    if state.selected_belt is not None:
        belt = next((b for b in world.belts if b.id == state.selected_belt), None)
        if belt is not None:
            belt_section(state, belt)
            return
    if state.selected_id is None:
        imgui.text_disabled("Click a body to inspect it.")
        return
    body = world.get(state.selected_id)
    _overview(state, body)
    _orbit_section(state, body)
    engine_section(state, body)
    _physics_section(state, body)
    _appearance_section(state, body)
    _rings_section(state, body)
    _comet_section(state, body)
    imgui.separator()
    if imgui.button("Focus"):
        commands.focus(state, body.id)
    imgui.same_line()
    if imgui.button("Remove..."):
        request_remove(body.id)


def time_toolbar(state: AppState) -> None:
    """Play/Pause, discrete speed slider, sim clock and the warp-limited flag (one row)."""
    sim = state.scenario.simulation
    if imgui.button("Play" if sim.paused else "Pause", (60, 0)):
        commands.toggle_pause(state)
    imgui.same_line()
    idx = min(range(len(commands.WARP_STEPS)), key=lambda i: abs(commands.WARP_STEPS[i] - sim.time_warp))
    imgui.set_next_item_width(TOOLBAR_SLIDER_WIDTH)
    changed, idx = imgui.slider_int(
        "##warp",
        idx,
        0,
        len(commands.WARP_STEPS) - 1,
        warp_label(sim.time_warp),
        imgui.SliderFlags_.always_clamp,
    )
    if changed:
        commands.set_warp_index(state, idx)
    imgui.same_line()
    imgui.text(sim_clock(state.scenario.epoch, sim.world.time))
    if sim.warp_limited:
        imgui.same_line()
        imgui.text_colored(WARP_LIMITED_COLOR, f"warp limited ({sim.effective_warp:.3g}x)")


_SETTINGS_POPUP = "Simulation settings"
_settings: dict = {"open": False}


def request_settings(state: AppState) -> None:
    sim = state.scenario.simulation
    _settings.update(
        open=True,
        name=state.scenario.name,
        max_dt=f"{sim.max_dt:g}",
        substeps=sim.max_substeps,
        start_paused=state.scenario.start_paused,
        pause_before_burn=sim.pause_before_burn,
        perturbations=sim.perturbations,
        error="",
    )


def _apply_settings_draft(state: AppState) -> bool:
    try:
        max_dt = parse_quantity(_settings["max_dt"], "s")
    except ValueError as err:
        _settings["error"] = f"max step: {err}"
        return False
    try:
        session.apply_settings(
            state,
            _settings["name"],
            max_dt,
            _settings["substeps"],
            _settings["start_paused"],
            _settings["pause_before_burn"],
            _settings["perturbations"],
        )
    except ValueError as err:
        _settings["error"] = str(err)
        return False
    return True


def draw_settings_dialog(state: AppState) -> None:
    """The Simulation > Settings modal. Call once per frame from the top level of the GUI."""
    if _settings["open"]:
        _settings["open"] = False
        imgui.open_popup(_SETTINGS_POPUP)
    opened, _ = imgui.begin_popup_modal(_SETTINGS_POPUP, None, imgui.WindowFlags_.always_auto_resize)
    if not opened:
        return
    _, _settings["name"] = imgui.input_text("Name", _settings["name"])
    _, _settings["max_dt"] = imgui.input_text("Max step", _settings["max_dt"])
    if imgui.is_item_hovered():
        imgui.set_tooltip("Longest integrator step, e.g. 10 s or 1 min")
    _, _settings["substeps"] = imgui.input_int("Max substeps", _settings["substeps"])
    _, _settings["start_paused"] = imgui.checkbox("Start paused", _settings["start_paused"])
    _, _settings["pause_before_burn"] = imgui.checkbox(
        "Pause before each burn", _settings["pause_before_burn"]
    )
    _, _settings["perturbations"] = imgui.checkbox("Drag and J2", _settings["perturbations"])
    if imgui.is_item_hovered():
        imgui.set_tooltip("Atmospheric drag and planet oblateness (J2) on satellites and asteroids")
    if _settings["error"]:
        imgui.text_colored(ERROR_COLOR, _settings["error"])
    if imgui.button("OK") and _apply_settings_draft(state):
        imgui.close_current_popup()
    imgui.same_line()
    if imgui.button("Cancel"):
        imgui.close_current_popup()
    imgui.end_popup()


def events_panel(state: AppState) -> None:
    events = state.scenario.simulation.events
    if not events:
        imgui.text_disabled("No events yet.")
        return
    imgui.begin_child("events_scroll")
    at_bottom = imgui.get_scroll_y() >= imgui.get_scroll_max_y()
    for ev in events:
        imgui.text(f"{format_duration(ev.time)}  {commands.event_text(ev)}")
    if at_bottom:
        imgui.set_scroll_here_y(1.0)
    imgui.end_child()


def status_bar(state: AppState) -> None:
    imgui.text(state.status)


def _menu_belts(state: AppState, belts: list[Belt]) -> None:
    for belt in belts:
        imgui.push_id(f"belt{belt.id}")
        if imgui.menu_item(belt_label(belt), "", belt.id == state.selected_belt)[0]:
            commands.select_belt(state, belt.id)
        imgui.pop_id()


def _menu_node(state: AppState, node: Node, belts: dict[int, list[Belt]]) -> None:
    imgui.push_id(node.body_id)  # names are not unique; ids scope each body's menu items
    if imgui.begin_menu(node.name):
        _body_actions(state, node.body_id)
        if node.children or belts.get(node.body_id):
            imgui.separator()
            for group, kids in chunk_children(node.children):
                if not group:
                    for kid in kids:
                        _menu_node(state, kid, belts)
                    continue
                imgui.push_id(kids[0].body_id)  # chunk labels can repeat
                if imgui.begin_menu(group):
                    for kid in kids:
                        _menu_node(state, kid, belts)
                    imgui.end_menu()
                imgui.pop_id()
        _menu_belts(state, belts.get(node.body_id, []))
        imgui.end_menu()
    imgui.pop_id()


def _bodies_menu(state: AppState) -> None:
    world = state.scenario.simulation.world
    belts = belts_by_anchor(world)
    for root in tree(world):
        _menu_node(state, root, belts)
    imgui.separator()
    if imgui.menu_item("Add body...", "Ctrl+A", False)[0]:
        add_body_dialog.request_open(state)
    if imgui.menu_item("Add belt...", "", False)[0]:
        belt_dialog.request_open(state)


def _simulation_menu(state: AppState) -> None:
    sim = state.scenario.simulation
    if imgui.menu_item("Play" if sim.paused else "Pause", "Space", False)[0]:
        commands.toggle_pause(state)
    if imgui.begin_menu("Speed"):
        for step in commands.WARP_STEPS:
            if imgui.menu_item(warp_label(step), "", sim.time_warp == step)[0]:
                sim.time_warp = step
        imgui.end_menu()
    if imgui.menu_item("Reset to start", "Ctrl+R", False)[0]:
        session.reset_to_start(state)
    imgui.separator()
    if imgui.menu_item("Settings...", "", False)[0]:
        request_settings(state)


def menu_bar(state: AppState) -> None:
    if imgui.begin_menu("File"):
        if imgui.menu_item("New...", "Ctrl+N", False)[0]:
            dialogs.act(state, Pending.NEW)
        if imgui.menu_item("Open...", "Ctrl+O", False)[0]:
            dialogs.act(state, Pending.OPEN)
        if imgui.menu_item("Save", "Ctrl+S", False)[0]:
            dialogs.save(state)
        if imgui.menu_item("Save As...", "", False)[0]:
            dialogs.save_as_dialog(state)
        imgui.separator()
        if imgui.menu_item("Import satellites (TLE)...", "", False)[0]:
            tle_dialog.request_open()
        imgui.separator()
        if imgui.menu_item("Quit", "", False)[0]:
            dialogs.act(state, Pending.QUIT)
        imgui.end_menu()
    if imgui.begin_menu("Bodies"):
        _bodies_menu(state)
        imgui.end_menu()
    if imgui.begin_menu("Simulation"):
        _simulation_menu(state)
        imgui.end_menu()
    if imgui.begin_menu("View"):
        opts = state.options
        _, opts.show_orbits = imgui.menu_item("Orbits", "", opts.show_orbits)
        _, opts.show_trails = imgui.menu_item("Trails", "", opts.show_trails)
        _, opts.exaggerate = imgui.menu_item("Exaggerate sizes", "", opts.exaggerate)
        imgui.separator()
        if imgui.menu_item("Lighting & display...", "", False)[0]:
            window = hello_imgui.get_runner_params().docking_params.dockable_window_of_name(
                LIGHTING_WINDOW
            )
            if window is not None:
                window.is_visible = True
                window.focus_window_at_next_frame = True
        imgui.end_menu()


def direction_to_angles(direction) -> tuple[float, float]:
    """(azimuth, elevation) in degrees of a world-space direction (azimuth about +z from +x)."""
    x, y, z = (float(c) for c in direction)
    n = math.sqrt(x * x + y * y + z * z)
    if n == 0:
        return 0.0, 0.0
    return math.degrees(math.atan2(y, x)), math.degrees(math.asin(max(-1.0, min(1.0, z / n))))


def angles_to_direction(azimuth_deg: float, elevation_deg: float) -> tuple[float, float, float]:
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    return (math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))


def set_trail_length(state: AppState, length: int) -> None:
    """Change the trail capacity; the old trails are replaced by empty ones of the new size."""
    length = min(max(length, TRAIL_LENGTH_RANGE[0]), TRAIL_LENGTH_RANGE[1])
    state.options.trail_length = length
    if state.trails.capacity != length:
        state.trails = Trails(length)


_intensity_edit: dict = {"text": None, "error": ""}
_custom_colour = {"on": False}  # the user picked "Custom" (even if the colour equals a preset)


def _temperature_name(color) -> str:
    if _custom_colour["on"]:
        return "Custom"
    for name, rgb in COLOR_TEMPERATURES.items():
        if tuple(rgb) == tuple(color):
            return name
    return "Custom"


def lighting_panel(state: AppState) -> None:
    """Lighting and display options. These are view settings: they never dirty the scenario."""
    opts = state.options
    pct = opts.light_intensity * 100.0
    lo, hi = INTENSITY_RANGE[0] * 100.0, INTENSITY_RANGE[1] * 100.0
    changed, pct = imgui.slider_float(
        "Intensity (%)", pct, lo, hi, "%.0f", imgui.SliderFlags_.always_clamp
    )
    if changed:
        opts.light_intensity = pct / 100.0
        _intensity_edit["text"] = None
    # typed value: committed on Enter or when the field loses focus, never per keystroke
    shown = _intensity_edit["text"] if _intensity_edit["text"] is not None else f"{pct:.0f}"
    entered, text = imgui.input_text(
        "Exact (%)", shown, imgui.InputTextFlags_.enter_returns_true
    )
    if imgui.is_item_active():
        _intensity_edit["text"] = text
    if entered or imgui.is_item_deactivated_after_edit():
        try:
            opts.light_intensity = parse_intensity_percent(text)
            _intensity_edit["error"] = ""
        except ValueError as err:
            _intensity_edit["error"] = str(err)
        _intensity_edit["text"] = None
    if _intensity_edit["error"]:
        imgui.text_colored(ERROR_COLOR, _intensity_edit["error"])

    current = _temperature_name(opts.light_color)
    if imgui.begin_combo("Colour", current):
        for name, rgb in COLOR_TEMPERATURES.items():
            if imgui.selectable(name, name == current)[0]:
                opts.light_color = tuple(rgb)
                _custom_colour["on"] = False
        if imgui.selectable("Custom", current == "Custom")[0]:
            _custom_colour["on"] = True
        imgui.end_combo()
    if current == "Custom":
        _, rgb = imgui.color_edit3("Custom colour", list(opts.light_color))
        opts.light_color = (rgb[0], rgb[1], rgb[2])

    amb = opts.ambient * 100.0
    changed, amb = imgui.slider_float(
        "Ambient (%)",
        amb,
        AMBIENT_RANGE[0] * 100.0,
        AMBIENT_RANGE[1] * 100.0,
        "%.1f",
        imgui.SliderFlags_.always_clamp,
    )
    if changed:
        opts.ambient = amb / 100.0

    if imgui.begin_combo("Light source", LIGHT_MODE_LABELS[opts.light_mode]):
        for mode, label in LIGHT_MODE_LABELS.items():
            if imgui.selectable(label, mode == opts.light_mode)[0]:
                opts.light_mode = mode
        imgui.end_combo()
    if opts.light_mode == LightMode.FIXED:
        az, el = direction_to_angles(opts.fixed_direction)
        a_changed, az = imgui.slider_float(
            "Azimuth (deg)", az, -180.0, 180.0, "%.0f", imgui.SliderFlags_.always_clamp
        )
        e_changed, el = imgui.slider_float(
            "Elevation (deg)", el, -90.0, 90.0, "%.0f", imgui.SliderFlags_.always_clamp
        )
        if a_changed or e_changed:
            opts.fixed_direction = angles_to_direction(az, el)

    imgui.separator()
    _, opts.show_orbits = imgui.checkbox("Orbits", opts.show_orbits)
    _, opts.show_trails = imgui.checkbox("Trails", opts.show_trails)
    _, opts.show_labels = imgui.checkbox("Labels", opts.show_labels)
    _, opts.exaggerate = imgui.checkbox("Exaggerate sizes", opts.exaggerate)
    _, opts.show_belts = imgui.checkbox("Belts", opts.show_belts)
    _, opts.show_rings = imgui.checkbox("Rings", opts.show_rings)
    _, opts.show_tails = imgui.checkbox("Comet tails", opts.show_tails)
    _, opts.min_px = imgui.slider_float(
        "Minimum size (px)",
        opts.min_px,
        MIN_PX_RANGE[0],
        MIN_PX_RANGE[1],
        "%.1f",
        imgui.SliderFlags_.always_clamp,
    )
    changed, length = imgui.slider_int(
        "Trail length",
        opts.trail_length,
        TRAIL_LENGTH_RANGE[0],
        TRAIL_LENGTH_RANGE[1],
        "%d",
        imgui.SliderFlags_.always_clamp,
    )
    if changed:
        opts.trail_length = min(max(length, TRAIL_LENGTH_RANGE[0]), TRAIL_LENGTH_RANGE[1])
        # the Trails are rebuilt on release, not on every drag step
    if imgui.is_item_deactivated_after_edit() or (
        changed and not imgui.is_item_active()  # typed (ctrl-click) or keyboard edit
    ):
        set_trail_length(state, opts.trail_length)
