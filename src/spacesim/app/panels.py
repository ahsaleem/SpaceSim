"""Dockable panels: Bodies, Inspector, Time, Events, and the status bar."""

from __future__ import annotations

import math

from imgui_bundle import imgui

from spacesim.app import commands
from spacesim.app.format import format_distance, format_duration
from spacesim.app.state import AppState
from spacesim.core.hierarchy import osculating_elements
from spacesim.core.units import G
from spacesim.core.world import World

WARP_LIMITED_COLOR = imgui.ImVec4(1.0, 0.3, 0.3, 1.0)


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
        _row("a", "inf" if el.is_open else format_distance(el.a))
        _row("e", f"{el.e:.5f}")
        _row("i", f"{math.degrees(el.i):.3f} deg")
        _row("Period", "escape" if el.is_open else format_duration(el.period(mu)))
        _row("Periapsis", format_distance(el.periapsis))
        _row("Apoapsis", "inf" if el.is_open else format_distance(el.apoapsis))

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
