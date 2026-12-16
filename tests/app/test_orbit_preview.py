import math

import numpy as np
import pytest

from spacesim.app.orbit_draft import OrbitDraft
from spacesim.app.orbit_preview import (
    Handle,
    PreviewView,
    apoapsis_px,
    body_px,
    drag,
    ellipse_px,
    focus_px,
    hit_handle,
    parent_radius_px,
    periapsis_px,
)


@pytest.fixture
def ellipse_draft(sun_earth_moon_iss):
    w = sun_earth_moon_iss
    draft = OrbitDraft.for_parent(w, w.find("Earth").id, 1000.0)
    draft.a = 2e7
    draft.e = 0.5
    draft.nu = 1.0
    return draft


@pytest.fixture
def view():
    return PreviewView(300, 220)


def test_periapsis_left_apoapsis_right_of_focus(ellipse_draft, view):
    fx, _ = focus_px(ellipse_draft, view)
    assert periapsis_px(ellipse_draft, view)[0] < fx < apoapsis_px(ellipse_draft, view)[0]


@pytest.mark.parametrize("e", [0.0, 0.9])
@pytest.mark.parametrize("size", [(312.0, 218.0), (200.0, 400.0), (300.0, 220.0)])
def test_whole_ellipse_stays_inside_the_box(ellipse_draft, e, size):
    ellipse_draft.e = e
    v = PreviewView(*size)
    pts = ellipse_px(ellipse_draft, v, 720)
    assert pts[:, 0].min() >= 0 and pts[:, 0].max() <= size[0]
    assert pts[:, 1].min() >= 0 and pts[:, 1].max() <= size[1]
    # and it fills 90 % of the limiting axis
    fill = max(np.ptp(pts[:, 0]) / size[0], np.ptp(pts[:, 1]) / size[1])
    assert fill == pytest.approx(0.9, rel=0.02)


def test_hit_handles(ellipse_draft, view):
    assert hit_handle(ellipse_draft, view, *apoapsis_px(ellipse_draft, view)) is Handle.APOAPSIS
    assert hit_handle(ellipse_draft, view, *periapsis_px(ellipse_draft, view)) is Handle.PERIAPSIS
    assert hit_handle(ellipse_draft, view, *body_px(ellipse_draft, view)) is Handle.BODY
    assert hit_handle(ellipse_draft, view, 1, 1) is Handle.NONE


def test_drag_apoapsis_outward_keeps_periapsis(ellipse_draft, view):
    rp = ellipse_draft.elements().periapsis
    ax, ay = apoapsis_px(ellipse_draft, view)
    drag(ellipse_draft, view, Handle.APOAPSIS, ax + 20, ay)
    assert ellipse_draft.elements().periapsis == pytest.approx(rp)
    assert ellipse_draft.elements().apoapsis > rp * 3


def test_drag_periapsis_keeps_apoapsis(ellipse_draft, view):
    ra = ellipse_draft.apoapsis
    px, py = periapsis_px(ellipse_draft, view)
    drag(ellipse_draft, view, Handle.PERIAPSIS, px + 10, py)
    assert ellipse_draft.apoapsis == pytest.approx(ra)
    assert ellipse_draft.periapsis < 1e7


def test_drag_body_sets_true_anomaly(ellipse_draft, view):
    fx, fy = focus_px(ellipse_draft, view)
    drag(ellipse_draft, view, Handle.BODY, fx, fy - 50)  # straight above the focus
    assert ellipse_draft.nu == pytest.approx(3 * math.pi / 2)
    drag(ellipse_draft, view, Handle.BODY, fx + 50, fy)  # apoapsis side
    assert ellipse_draft.nu == pytest.approx(math.pi)


def test_click_empty_canvas_sets_eccentricity_within_limits(ellipse_draft, view):
    fx, fy = focus_px(ellipse_draft, view)
    scale = view.scale(ellipse_draft)
    drag(ellipse_draft, view, Handle.NONE, fx + 30, fy)
    assert ellipse_draft.e == pytest.approx(30 / (ellipse_draft.a * scale))
    drag(ellipse_draft, view, Handle.NONE, fx + 5000, fy)
    assert ellipse_draft.e == pytest.approx(ellipse_draft.max_e())
    assert ellipse_draft.periapsis >= ellipse_draft.parent_radius


def test_tiny_parent_still_drawn_at_least_3px(ellipse_draft, view):
    ellipse_draft.parent_radius = 1.0
    assert parent_radius_px(ellipse_draft, view) == 3.0


def test_periapsis_handle_wins_when_body_sits_on_it(ellipse_draft, view):
    ellipse_draft.nu = 0.0
    assert hit_handle(ellipse_draft, view, *periapsis_px(ellipse_draft, view)) is Handle.PERIAPSIS


def test_body_grabbable_anywhere_on_ellipse(ellipse_draft, view):
    ellipse_draft.nu = 0.0
    saved = ellipse_draft.nu
    ellipse_draft.nu = 2.0
    x, y = body_px(ellipse_draft, view)
    ellipse_draft.nu = saved
    assert hit_handle(ellipse_draft, view, x, y) is Handle.BODY
    drag(ellipse_draft, view, Handle.BODY, x, y)
    assert ellipse_draft.nu == pytest.approx(2.0)


@pytest.mark.parametrize("handle", [Handle.APOAPSIS, Handle.PERIAPSIS])
def test_held_drag_does_not_run_away(ellipse_draft, view, handle):
    pos = apoapsis_px if handle is Handle.APOAPSIS else periapsis_px
    r0 = ellipse_draft.apoapsis if handle is Handle.APOAPSIS else ellipse_draft.periapsis
    px, py = pos(ellipse_draft, view)
    view.freeze(ellipse_draft)
    target = (px + 20, py)
    drag(ellipse_draft, view, handle, *target)
    first = ellipse_draft.apoapsis if handle is Handle.APOAPSIS else ellipse_draft.periapsis
    drag(ellipse_draft, view, handle, *target)
    second = ellipse_draft.apoapsis if handle is Handle.APOAPSIS else ellipse_draft.periapsis
    assert second == pytest.approx(first)
    drag(ellipse_draft, view, handle, px, py)
    back = ellipse_draft.apoapsis if handle is Handle.APOAPSIS else ellipse_draft.periapsis
    assert back == pytest.approx(r0)
    view.unfreeze()


def test_click_eccentricity_uses_the_same_fit_in_a_short_box(ellipse_draft):
    v = PreviewView(400.0, 100.0)
    ellipse_draft.e = 0.0
    fx, fy = focus_px(ellipse_draft, v)
    scale = v.scale(ellipse_draft)
    drag(ellipse_draft, v, Handle.NONE, fx + 0.3 * ellipse_draft.a * scale, fy)
    assert ellipse_draft.e == pytest.approx(0.3)
