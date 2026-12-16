"""Dockable panels: Bodies, Inspector, Time, Events, and the status bar."""

from __future__ import annotations

import math

from imgui_bundle import hello_imgui, imgui

from spacesim.app import commands, dialogs
from spacesim.app.format import format_distance, format_duration
from spacesim.app.state import AppState
from spacesim.core.bodies import Body, BodyKind
from spacesim.core.hierarchy import find_primary, osculating_elements
from spacesim.core.kepler import OrbitalElements
from spacesim.core.units import G, parse_quantity
from spacesim.core.world import World

WARP_LIMITED_COLOR = imgui.ImVec4(1.0, 0.3, 0.3, 1.0)
ERROR_COLOR = imgui.ImVec4(1.0, 0.3, 0.3, 1.0)

# (label, default unit) of the orbital element fields, in OrbitalElements.from_a order
ELEMENT_FIELDS = (
    ("a", "m"),
    ("e", None),
    ("i", "deg"),
    ("RAAN", "deg"),
    ("argp", "deg"),
    ("nu", "deg"),
)


def _tree_node(state: AppState, world: World, body_id: int, children: dict) -> None:
    body = world.get(body_id)
    kids = children.get(body_id, [])
    flags = (
        imgui.TreeNodeFlags_.open_on_arrow
        | imgui.TreeNodeFlags_.default_open
        | imgui.TreeNodeFlags_.span_avail_width
    )
    if not kids:
        flags |= imgui.TreeNodeFlags_.leaf
    if body_id == state.selected_id:
        flags |= imgui.TreeNodeFlags_.selected
    imgui.push_id(body_id)
    is_open = imgui.tree_node_ex(f"{body.name}  ({body.kind})", flags)
    if imgui.is_item_clicked() and not imgui.is_item_toggled_open():
        commands.select(state, body_id)
    if imgui.is_item_hovered() and imgui.is_mouse_double_clicked(imgui.MouseButton_.left):
        commands.focus(state, body_id)
    if is_open:
        for kid in kids:
            _tree_node(state, world, kid, children)
        imgui.tree_pop()
    imgui.pop_id()


def bodies_panel(state: AppState) -> None:
    world = state.scenario.simulation.world
    imgui.text_disabled(state.scenario.name)
    live = {b.id for b in world.bodies}
    children: dict[int | None, list[int]] = {}
    for b in world.bodies:
        parent = b.parent_id if b.parent_id in live else None
        children.setdefault(parent, []).append(b.id)
    for root in children.get(None, []):
        _tree_node(state, world, root, children)


def _row(label: str, value: str) -> None:
    imgui.text_disabled(label)
    imgui.same_line(110)
    imgui.text(value)


# Edit buffer of the Inspector's element fields, relative to the body's parent (the frame
# apply_elements uses). Refilled when the selection or the scenario changes.
_edit: dict = {"scenario": None, "body_id": None, "fields": [""] * 6, "error": ""}


def _fill_buffer(state: AppState, body_id: int, el: OrbitalElements) -> None:
    deg = math.degrees
    _edit["scenario"] = state.scenario
    _edit["body_id"] = body_id
    _edit["fields"] = [
        f"{el.a:.10g} m",
        f"{el.e:.10g}",
        f"{deg(el.i):.8g} deg",
        f"{deg(el.raan):.8g} deg",
        f"{deg(el.argp):.8g} deg",
        f"{deg(el.nu):.8g} deg",
    ]
    _edit["error"] = ""


def buffer_is_stale(state: AppState, body_id: int) -> bool:
    """True when the edit buffer belongs to another body or scenario (ids restart per World)."""
    return _edit["scenario"] is not state.scenario or _edit["body_id"] != body_id


def parse_elements(fields: list[str]) -> OrbitalElements:
    """Parse element strings (unit strings accepted); raises ValueError with a readable message."""
    values = []
    for (label, unit), text in zip(ELEMENT_FIELDS, fields, strict=True):
        try:
            # parse_quantity returns SI: metres and radians
            values.append(float(text) if unit is None else parse_quantity(text, unit))
        except ValueError as err:
            raise ValueError(f"{label}: {err}") from None
    return OrbitalElements.from_a(*values)


def _element_editor(state: AppState, body: Body) -> None:
    el = commands.parent_elements(state, body.id)
    if el is None:
        return
    if buffer_is_stale(state, body.id):
        _fill_buffer(state, body.id, el)
    parent_name = state.scenario.simulation.world.get(body.parent_id).name
    imgui.separator()
    imgui.text_disabled(f"Edit orbit relative to {parent_name}")
    for k, (label, _) in enumerate(ELEMENT_FIELDS):
        imgui.text(label)
        imgui.same_line(60)
        imgui.set_next_item_width(-1)
        _, _edit["fields"][k] = imgui.input_text(f"##el{k}", _edit["fields"][k])
    if imgui.button("Apply"):
        try:
            commands.apply_elements(state, body.id, parse_elements(_edit["fields"]))
            _edit["error"] = ""
        except ValueError as err:
            _edit["error"] = str(err)
    imgui.same_line()
    if imgui.button("Reset"):
        _fill_buffer(state, body.id, el)
    if _edit["error"]:
        imgui.push_style_color(imgui.Col_.text, ERROR_COLOR)
        imgui.text_wrapped(_edit["error"])
        imgui.pop_style_color()


def inspector_panel(state: AppState) -> None:
    world = state.scenario.simulation.world
    if state.selected_id is None:
        imgui.text_disabled("Click a body to inspect it.")
        return
    body = world.get(state.selected_id)
    _row("Name", body.name)
    _row("Kind", str(body.kind))
    _row("Mass", f"{body.mass:.4e} kg")
    _row("Radius", format_distance(body.radius))

    osc = osculating_elements(world, body.id)
    if osc is None:
        for label in ("Primary", "a", "e", "i", "Period", "Periapsis", "Apoapsis"):
            _row(label, "-")
    else:
        primary_id, el = osc
        mu = G * (body.mass + world.get(primary_id).mass)
        _row("Primary", world.get(primary_id).name)
        _row("Period", "escape" if el.is_open else format_duration(el.period(mu)))
        _row("Periapsis", format_distance(el.periapsis))
        _row("Apoapsis", "inf" if el.is_open else format_distance(el.apoapsis))

    _element_editor(state, body)

    imgui.separator()
    if imgui.button("Focus"):
        commands.focus(state, body.id)
    imgui.same_line()
    if imgui.button("Remove"):
        commands.remove_body(state, body.id)


def time_panel(state: AppState) -> None:
    sim = state.scenario.simulation
    _, sim.paused = imgui.checkbox("Paused", sim.paused)
    imgui.same_line()
    if imgui.button("<<"):
        commands.warp_down(state)
    imgui.same_line()
    if imgui.button(">>"):
        commands.warp_up(state)
    imgui.same_line()
    imgui.text(f"warp {sim.time_warp:g}x")
    imgui.same_line()
    imgui.text_disabled(f"(effective {sim.effective_warp:.3g}x)")
    if sim.warp_limited:
        imgui.same_line()
        imgui.text_colored(WARP_LIMITED_COLOR, "warp limited")
    imgui.text(f"Sim time: {format_duration(sim.world.time)}")


def events_panel(state: AppState) -> None:
    events = state.scenario.simulation.events
    if not events:
        imgui.text_disabled("No collisions yet.")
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


ADD_POPUP = "Add body"
DEFAULT_NEW_COLOR = (1.0, 1.0, 1.0)
_KINDS = list(BodyKind)
_add: dict = {"open": False}


def request_add_body() -> None:
    """Ask for the Add body modal to open (it opens from add_body_modal, in its own ID scope)."""
    _add["open"] = True


def default_parent(state: AppState, massive_ids: list[int]) -> int:
    """Index into `massive_ids`: the selection if massive, else its primary, else the focus."""
    world = state.scenario.simulation.world
    sel = state.selected_id
    candidates = []
    if sel is not None and sel in {b.id for b in world.bodies}:
        candidates += [sel, find_primary(world, sel)]
    candidates.append(state.camera.target_id)
    for cand in candidates:
        if cand in massive_ids:
            return massive_ids.index(cand)
    return 0


def _reset_add(state: AppState) -> None:
    world = state.scenario.simulation.world
    massive = [b.id for b in world.bodies if b.is_massive]
    _add.update(
        name="",
        kind=_KINDS.index(BodyKind.SATELLITE),
        mass="1000 kg",
        radius="1 m",
        parent_row=default_parent(state, massive),
        fields=["7000 km", "0", "0 deg", "0 deg", "0 deg", "0 deg"],
        error="",
    )


def _build_body(state: AppState, parent_id: int) -> tuple[Body, OrbitalElements]:
    """Parse the modal's fields; raises ValueError with a readable message."""
    name = _add["name"].strip()
    if not name:
        raise ValueError("name: required")
    if state.scenario.simulation.world.find(name) is not None:
        raise ValueError(f"name: '{name}' is already used")
    try:
        mass = parse_quantity(_add["mass"], "kg")
        radius = parse_quantity(_add["radius"], "m")
    except ValueError as err:
        raise ValueError(f"mass/radius: {err}") from None
    body = Body(name, _KINDS[_add["kind"]], mass, radius, color=DEFAULT_NEW_COLOR)
    return body, parse_elements(_add["fields"])


def add_body_modal(state: AppState) -> None:
    """Draw the Add body modal. Call once per frame from the top level of the GUI."""
    if _add["open"]:
        _add["open"] = False
        _reset_add(state)
        imgui.open_popup(ADD_POPUP)
    opened, _ = imgui.begin_popup_modal(ADD_POPUP, None, imgui.WindowFlags_.always_auto_resize)
    if not opened:
        return
    world = state.scenario.simulation.world
    massive = [b for b in world.bodies if b.is_massive]
    if not massive:
        imgui.text("There is no star, planet, moon or black hole to orbit.")
    else:
        _, _add["name"] = imgui.input_text("Name", _add["name"])
        _, _add["kind"] = imgui.combo("Kind", _add["kind"], [str(k) for k in _KINDS])
        _, _add["mass"] = imgui.input_text("Mass", _add["mass"])
        _, _add["radius"] = imgui.input_text("Radius", _add["radius"])
        names = [b.name for b in massive]
        _add["parent_row"] = min(_add["parent_row"], len(names) - 1)
        _, _add["parent_row"] = imgui.combo("Parent", _add["parent_row"], names)
        for k, (label, _) in enumerate(ELEMENT_FIELDS):
            _, _add["fields"][k] = imgui.input_text(f"{label}##add", _add["fields"][k])
        if _add["error"]:
            imgui.text_colored(ERROR_COLOR, _add["error"])
        if imgui.button("Add"):
            try:
                parent = massive[_add["parent_row"]]
                body, el = _build_body(state, parent.id)
                commands.add_body(state, body, parent.id, el)
                imgui.close_current_popup()
            except ValueError as err:
                _add["error"] = str(err)
        imgui.same_line()
    if imgui.button("Cancel"):
        imgui.close_current_popup()
    imgui.end_popup()


def menu_bar(state: AppState) -> None:
    if imgui.begin_menu("File"):
        if imgui.menu_item("Open...", "Ctrl+O", False)[0]:
            dialogs.open_dialog(state)
        if imgui.menu_item("Save", "Ctrl+S", False)[0]:
            dialogs.save(state)
        if imgui.menu_item("Save As...", "", False)[0]:
            dialogs.save_as_dialog(state)
        imgui.separator()
        if imgui.menu_item("Quit", "", False)[0]:
            hello_imgui.get_runner_params().app_shall_exit = True
        imgui.end_menu()
    if imgui.begin_menu("Edit"):
        if imgui.menu_item("Add body...", "", False)[0]:
            request_add_body()
        imgui.end_menu()
    if imgui.begin_menu("View"):
        opts = state.options
        _, opts.show_orbits = imgui.menu_item("Orbits", "", opts.show_orbits)
        _, opts.show_trails = imgui.menu_item("Trails", "", opts.show_trails)
        _, opts.exaggerate = imgui.menu_item("Exaggerate sizes", "", opts.exaggerate)
        imgui.end_menu()
