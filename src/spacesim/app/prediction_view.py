"""Trajectory prediction for the selected craft: when to (re)start it, and its on-screen labels.

Pure functions over AppState (no imgui, no GL). The path itself is drawn by the renderer.
"""

from __future__ import annotations

import time

import numpy as np

from spacesim.app.format import format_countdown, format_distance, format_duration
from spacesim.app.state import AppState
from spacesim.core.bodies import TEST_PARTICLE_KINDS, Body
from spacesim.core.prediction import MarkerKind, PredictedPath, Predictor
from spacesim.core.propulsion import Maneuver
from spacesim.render.camera import project_to_screen

PREDICTION_SLICE = 0.004  # s of wall clock per frame, construction included
PREDICTION_REFRESH = 2.0  # s of real time before a finished prediction is redone
CIRCULAR_SPREAD = 1e-3  # (ap - pe) / (ap + pe) below this: no Pe / Ap labels


def _clear(state: AppState) -> None:
    state.prediction = None
    state.prediction_key = None
    state.prediction_shown = None


def _craft(state: AppState) -> Body | None:
    """The selected body if it is a test particle with an engine and something to predict."""
    if state.selected_id is None:
        return None
    world = state.scenario.simulation.world
    try:
        body = world.get(state.selected_id)
    except KeyError:
        return None
    if body.kind not in TEST_PARTICLE_KINDS or body.engine is None:
        return None
    if not body.maneuvers and not any(state.burn_draft):
        return None
    return body


def displayed_path(state: AppState) -> PredictedPath | None:
    """The path to draw and label: the finished old one while a timed refresh recomputes."""
    p = state.prediction
    if p is None:
        return None
    if state.prediction_shown is not None and not p.path.done:
        return state.prediction_shown
    return p.path


def _has(world, body_id: int) -> bool:
    try:
        world.index_of(body_id)
    except KeyError:
        return False
    return True


def update_prediction(state: AppState, now: float, slice_s: float = PREDICTION_SLICE) -> None:
    """Start, restart, drop or advance the selected craft's prediction by one slice."""
    started = time.perf_counter()
    state.sync_burn_draft()
    sim = state.scenario.simulation
    world = sim.world
    body = _craft(state)
    if body is None:
        _clear(state)
        return
    key = (
        id(sim),
        world.edits,
        body.id,
        tuple((m.time, m.prograde, m.normal, m.radial) for m in body.maneuvers),
        state.burn_draft,
    )
    p = state.prediction
    restart = p is None or key != state.prediction_key
    if not restart and p.path.reference_id is not None and not _has(world, p.path.reference_id):
        restart = True  # its reference body is gone
    if not restart:
        first = p.path.times[0] if p.path.times else None
        restart = (
            p.path.done
            and now - state.prediction_started >= PREDICTION_REFRESH
            and first != world.time
        )
    if restart:
        # Only the timer: the plan is unchanged, so keep showing the finished path meanwhile.
        refresh = p is not None and key == state.prediction_key and p.path.done
        refresh = refresh and _has(world, p.path.reference_id)
        shown = p.path if refresh else None
        try:
            extra = [Maneuver(world.time, *state.burn_draft)] if any(state.burn_draft) else []
            p = Predictor(sim, body.id, extra)
        except ValueError:  # a draft that is not finite, or a craft that cannot be scheduled
            _clear(state)
            return
        state.prediction, state.prediction_key = p, key
        state.prediction_shown = shown
        state.prediction_started = now
    left = slice_s - (time.perf_counter() - started)
    if left > 0 and not p.path.done:
        p.advance(left)
    if p.path.done:
        state.prediction_shown = None


def prediction_markers(state: AppState, w: int, h: int) -> list[tuple[str, float, float]]:
    """(text, x, y) pixel anchors for the predicted path's labels, top-left origin."""
    path = displayed_path(state)
    if path is None or w < 1 or h < 1 or not path.markers:
        return []
    world = state.scenario.simulation.world
    try:
        ref = world.get(path.reference_id)  # by id: rows move when bodies come and go
        ref_pos = world.pos[world.index_of(ref.id)]
    except KeyError:
        return []
    cam = state.camera
    origin = np.zeros(3)
    if cam.target_id is not None:
        try:
            origin = world.pos[world.index_of(cam.target_id)]
        except KeyError:
            pass

    nodes = [m for m in path.markers if m.kind is MarkerKind.NODE]
    texts: list[tuple[object, str]] = []
    for m in path.markers:
        text = _marker_text(path, m, nodes, ref.radius, world.time)
        if text is not None:
            texts.append((m, text))
    if not texts:
        return []
    points = np.array([ref_pos + m.offset - origin for m, _ in texts], dtype=np.float64)
    px, visible = project_to_screen(points, cam.view(), cam.projection(w / h), w, h)
    return [
        (text, float(px[k, 0]), float(px[k, 1]))
        for k, (_, text) in enumerate(texts)
        if visible[k] and 0 <= px[k, 0] < w and 0 <= px[k, 1] < h
    ]


def _marker_text(path, m, nodes, radius: float, now: float) -> str | None:
    r = float(np.linalg.norm(m.offset))
    if m.kind is MarkerKind.NODE:
        k = next(i for i, n in enumerate(nodes) if n is m) + 1
        return f"Node {k}  {format_countdown(m.time - now)}"
    if m.kind is MarkerKind.PERIAPSIS or m.kind is MarkerKind.APOAPSIS:
        if _near_circular(path, m, nodes):
            return None
        label = "Pe" if m.kind is MarkerKind.PERIAPSIS else "Ap"
        return f"{label} {format_distance(r - radius)}"
    if m.kind is MarkerKind.ENCOUNTER:
        return f"{m.body_name} encounter in {format_duration(m.time - now)}"
    return f"Impact with {m.body_name} in {format_duration(m.time - now)}"


def _near_circular(path, m, nodes) -> bool:
    """True if the apsides of the segment `m` is in are too close in distance to mean anything."""
    same = [
        a for a in path.markers
        if a.kind in (MarkerKind.PERIAPSIS, MarkerKind.APOAPSIS) and a.segment == m.segment
    ]
    pe = [float(np.linalg.norm(a.offset)) for a in same if a.kind is MarkerKind.PERIAPSIS]
    ap = [float(np.linalg.norm(a.offset)) for a in same if a.kind is MarkerKind.APOAPSIS]
    if pe and ap:
        lo, hi = min(pe), max(ap)
    else:  # one apsis only (for example at a burn): judge by the segment's own samples
        radii = [
            float(np.linalg.norm(o)) for o, s in zip(path.offsets, path.segment) if s == m.segment
        ]
        if not radii:
            return False
        lo, hi = min(radii), max(radii)
    return hi + lo > 0 and (hi - lo) / (hi + lo) < CIRCULAR_SPREAD
