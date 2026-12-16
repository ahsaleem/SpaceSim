"""Inspector > Engine section: engine fields, delta-v budget, Burn now and manoeuvre nodes."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

from imgui_bundle import imgui

from spacesim.app import commands
from spacesim.app.format import format_countdown, format_distance
from spacesim.app.prediction_view import displayed_path
from spacesim.app.state import AppState
from spacesim.app.widgets import ERROR_COLOR
from spacesim.core.bodies import TEST_PARTICLE_KINDS, Body
from spacesim.core.maneuvers import NodeAt, node_time, planned_delta_v
from spacesim.core.propulsion import check_dv_components, delta_v_remaining
from spacesim.core.units import parse_quantity

DEFAULT_ISP = 300.0  # s
DEFAULT_PROPELLANT_FRACTION = 0.25
DEFAULT_NODE_DURATION = "10 min"
NODE_STEPS = (-10.0, -1.0, 1.0, 10.0)  # m/s

# Typed text and the last error of each field, keyed by (body id, field key).
_edits: dict[tuple[int, str], dict] = {}
_scenario_id: int | None = None  # the scenario the two dicts belong to
_add_node: dict[int, dict] = {}  # per body: chosen NodeAt and the duration text


def _fmt(value: float) -> str:
    return f"{value:.10g}"


def draft_text_after(active: bool, text: str | None, failed: bool) -> str | None:
    """Typed text to keep for a field this frame: None shows the real value again.

    The text stays while the field is being edited, and while its entry is rejected (so it sits
    beside its error). Otherwise (clicked away, Escape, or committed) the real value is shown.
    """
    return text if (active or failed) else None


def _typed_field(
    body_id: int, key: str, label: str, value: float, unit: str, commit: Callable[[float], None]
) -> None:
    """A typed quantity field: Enter or focus loss parses it (default `unit`) and calls `commit`."""
    edit = _edits.setdefault((body_id, key), {"text": None, "error": ""})
    shown = edit["text"] if edit["text"] is not None else _fmt(value)
    imgui.set_next_item_width(90)
    entered, text = imgui.input_text(label, shown, imgui.InputTextFlags_.enter_returns_true)
    active = imgui.is_item_active()
    if entered or imgui.is_item_deactivated_after_edit():
        try:
            commit(parse_quantity(text, unit))
            edit["error"] = ""
        except ValueError as err:
            edit["error"] = str(err)
    edit["text"] = draft_text_after(active, text, bool(edit["error"]))
    if edit["error"]:
        imgui.text_colored(ERROR_COLOR, edit["error"])


def _engine_fields(state: AppState, body: Body) -> None:
    engine = body.engine
    assert engine is not None

    def set_isp(v: float) -> None:
        commands.set_engine(state, body.id, v, engine.propellant)

    def set_propellant(v: float) -> None:
        commands.set_engine(state, body.id, engine.isp, v)

    _typed_field(body.id, "isp", "Isp (s)", engine.isp, "s", set_isp)
    _typed_field(body.id, "propellant", "Propellant (kg)", engine.propellant, "kg", set_propellant)


def _budget(body: Body) -> None:
    remaining = delta_v_remaining(body.mass, body.engine)
    planned = planned_delta_v(body)
    imgui.text(f"Delta-v remaining: {remaining:.1f} m/s")
    if planned > remaining:
        imgui.text_colored(ERROR_COLOR, f"Delta-v planned: {planned:.1f} m/s")
    else:
        imgui.text(f"Delta-v planned: {planned:.1f} m/s")
    imgui.text(f"Delta-v after plan: {max(0.0, remaining - planned):.1f} m/s")


def _burn_now(state: AppState, body: Body) -> None:
    imgui.separator_text("Burn now")
    for index, name in enumerate(("Prograde", "Normal", "Radial")):

        def commit(v: float, index: int = index) -> None:
            check_dv_components(v)
            draft = list(state.burn_draft)
            draft[index] = v
            state.burn_draft = (draft[0], draft[1], draft[2])

        _typed_field(body.id, f"burn{index}", f"{name} (m/s)", state.burn_draft[index], "m/s", commit)
    if imgui.button("Burn now"):
        try:
            commands.burn_now(state, body.id, *state.burn_draft)
            state.burn_draft = (0.0, 0.0, 0.0)  # the burn is done; do not predict it again
            _edits.setdefault((body.id, "burn_button"), {})["error"] = ""
        except ValueError as err:
            _edits[(body.id, "burn_button")] = {"error": str(err)}
    error = _edits.get((body.id, "burn_button"), {}).get("error", "")
    if error:
        imgui.text_colored(ERROR_COLOR, error)


def _node_problem(state: AppState, body: Body, at: NodeAt, duration_text: str) -> str:
    """Why a node cannot be placed there right now, or an empty string."""
    try:
        duration = parse_quantity(duration_text, "s") if at is NodeAt.IN else 0.0
        node_time(state.scenario.simulation.world, body.id, at, duration)
    except ValueError as err:
        return str(err)
    return ""


def _add_node_now(state: AppState, body: Body, ui: dict) -> None:
    duration = parse_quantity(ui["duration"], "s") if ui["at"] is NodeAt.IN else 0.0
    commands.add_node(state, body.id, ui["at"], duration)


def _add_node_row(state: AppState, body: Body) -> None:
    ui = _add_node.setdefault(body.id, {"at": NodeAt.PERIAPSIS, "duration": DEFAULT_NODE_DURATION})
    imgui.set_next_item_width(140)
    if imgui.begin_combo("##node_at", ui["at"].value):
        for at in NodeAt:
            problem = _node_problem(state, body, at, ui["duration"]) if at is not NodeAt.IN else ""
            flags = imgui.SelectableFlags_.disabled if problem else imgui.SelectableFlags_.none
            if imgui.selectable(at.value, at is ui["at"], flags)[0]:
                ui["at"] = at
            if problem and imgui.is_item_hovered(imgui.HoveredFlags_.allow_when_disabled):
                imgui.set_tooltip(problem)
        imgui.end_combo()
    if ui["at"] is NodeAt.IN:
        imgui.same_line()
        imgui.set_next_item_width(80)
        _, ui["duration"] = imgui.input_text("##node_in", ui["duration"])
        if imgui.is_item_hovered():
            imgui.set_tooltip("Time from now; seconds, or with a unit such as 10 min")
    problem = _node_problem(state, body, ui["at"], ui["duration"])
    imgui.same_line()
    imgui.begin_disabled(bool(problem))
    if imgui.button("Add node"):
        _guarded(body.id, "add_node", partial(_add_node_now, state, body, ui))
    imgui.end_disabled()
    error = _edits.get((body.id, "add_node"), {}).get("error", "")
    if error and not problem:
        imgui.text_colored(ERROR_COLOR, error)
    if problem:
        if imgui.is_item_hovered(imgui.HoveredFlags_.allow_when_disabled):
            imgui.set_tooltip(problem)
        imgui.text_colored(ERROR_COLOR, problem)


def _node_result(state: AppState, body: Body, node) -> str:
    """The orbit after this node as the prediction found it: altitudes of Pe and Ap."""
    path = displayed_path(state)
    if path is None or path.craft_id != body.id:
        return "computing..."
    burn = next((b for b in path.burns if abs(b.time - node.time) < 1e-3), None)
    if burn is None:
        return "computing..." if not path.done else "no result"
    if burn.periapsis is None:
        return "no orbit after this node"
    pe = format_distance(burn.periapsis - burn.primary_radius)
    ap = "open" if burn.apoapsis is None else format_distance(burn.apoapsis - burn.primary_radius)
    return f"Pe {pe} / Ap {ap}"


def _node_rows(state: AppState, body: Body) -> None:
    world = state.scenario.simulation.world
    live = {id(n) for n in body.maneuvers}
    for key in [k for k in _edits if k[0] == body.id and k[1].startswith("node:")]:
        if int(key[1].split(":")[1]) not in live:
            del _edits[key]  # the node fired, was removed or was replaced
    for node in list(body.maneuvers):
        imgui.push_id(str(id(node)))  # a Python id overflows imgui's int32 overload
        current = [node]  # the node as of now; a commit replaces it
        imgui.text(f"{format_countdown(node.time - world.time)}   |dv| {node.dv:.1f} m/s")
        imgui.text(_node_result(state, body, node))
        values = [node.prograde, node.normal, node.radial]
        for comp, name in enumerate(("Prograde", "Normal", "Radial")):

            def commit(v: float, comp: int = comp, current: list = current) -> None:
                m = current[0]
                new = [m.prograde, m.normal, m.radial]
                new[comp] = v
                current[0] = commands.set_node_dv(state, body.id, m, *new)

            _typed_field(body.id, f"node:{id(node)}:{comp}", f"{name}##v", values[comp], "m/s", commit)
            for step in NODE_STEPS:
                imgui.same_line()
                if imgui.small_button(f"{step:+.0f}##{comp}_{step}"):
                    _guarded(body.id, f"node:{id(node)}:btn", partial(commit, values[comp] + step))
        if imgui.button("Remove node"):
            _guarded(body.id, f"node:{id(node)}:btn", partial(commands.remove_node, state, body.id, current[0]))
        error = _edits.get((body.id, f"node:{id(node)}:btn"), {}).get("error", "")
        if error:
            imgui.text_colored(ERROR_COLOR, error)
        imgui.pop_id()


def _guarded(body_id: int, key: str, action: Callable[[], None]) -> None:
    """Run a button action; a ValueError becomes that button's error text instead of a crash."""
    try:
        action()
        _edits.pop((body_id, key), None)
    except ValueError as err:
        _edits[(body_id, key)] = {"text": None, "error": str(err)}


def engine_section(state: AppState, body: Body) -> None:
    """Draw the Engine section for a satellite or asteroid; does nothing for other bodies."""
    if body.kind not in TEST_PARTICLE_KINDS:
        return
    if not imgui.collapsing_header("Engine", imgui.TreeNodeFlags_.default_open):
        return
    global _scenario_id
    if _scenario_id != id(state.scenario):  # New, Open or Reset installed another scenario
        _edits.clear()
        _add_node.clear()
        _scenario_id = id(state.scenario)
    imgui.push_id("engine")
    if body.engine is None:
        if imgui.button("Add engine"):
            _guarded(
                body.id,
                "add_engine",
                partial(
                    commands.set_engine, state, body.id, DEFAULT_ISP, DEFAULT_PROPELLANT_FRACTION * body.mass
                ),
            )
        error = _edits.get((body.id, "add_engine"), {}).get("error", "")
        if error:
            imgui.text_colored(ERROR_COLOR, error)
        imgui.pop_id()
        return
    _engine_fields(state, body)
    _budget(body)
    _burn_now(state, body)
    imgui.separator_text("Manoeuvre nodes")
    _add_node_row(state, body)
    _node_rows(state, body)
    imgui.separator()
    if imgui.button("Remove engine"):
        commands.remove_engine(state, body.id)
        for key in [k for k in _edits if k[0] == body.id]:
            del _edits[key]
    imgui.pop_id()
