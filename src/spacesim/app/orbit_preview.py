"""Geometry of the 2D orbit preview canvas (no imgui, no GL).

Canvas coordinates are pixels, origin top-left, y down. Periapsis lies to the LEFT of the focus
and the true anomaly grows counter-clockwise on screen (periapsis, then below the focus, then
apoapsis), so dragging the body straight above the focus gives nu = 270 deg.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from spacesim.app.orbit_draft import OrbitDraft

FIT_FRACTION = 0.9
MIN_PARENT_PX = 3.0


@dataclass
class PreviewView:
    width: float
    height: float
    zoom: float = 1.0

    def scale(self, draft: OrbitDraft) -> float:
        """Pixels per metre: the apoapsis-to-periapsis span fills 90 % of the width at zoom 1."""
        return FIT_FRACTION * self.width / (2 * draft.a) * self.zoom

    def focus_px(self, draft: OrbitDraft) -> tuple[float, float]:
        """The ellipse is centred on the canvas, so the focus sits left of centre by a*e."""
        return self.width / 2 - draft.a * draft.e * self.scale(draft), self.height / 2


def focus_px(draft: OrbitDraft, view: PreviewView) -> tuple[float, float]:
    return view.focus_px(draft)


def _point(draft: OrbitDraft, view: PreviewView, r: float, nu: float) -> tuple[float, float]:
    fx, fy = view.focus_px(draft)
    s = view.scale(draft)
    return fx - r * s * math.cos(nu), fy + r * s * math.sin(nu)


def ellipse_px(draft: OrbitDraft, view: PreviewView, n: int = 128) -> np.ndarray:
    nu = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    r = draft.a * (1 - draft.e**2) / (1 + draft.e * np.cos(nu))
    fx, fy = view.focus_px(draft)
    s = view.scale(draft)
    return np.column_stack((fx - r * s * np.cos(nu), fy + r * s * np.sin(nu)))


def periapsis_px(draft: OrbitDraft, view: PreviewView) -> tuple[float, float]:
    return _point(draft, view, draft.periapsis, 0.0)


def apoapsis_px(draft: OrbitDraft, view: PreviewView) -> tuple[float, float]:
    return _point(draft, view, draft.apoapsis, math.pi)


def body_px(draft: OrbitDraft, view: PreviewView) -> tuple[float, float]:
    r = draft.a * (1 - draft.e**2) / (1 + draft.e * math.cos(draft.nu))
    return _point(draft, view, r, draft.nu)


def parent_radius_px(draft: OrbitDraft, view: PreviewView) -> float:
    return max(MIN_PARENT_PX, draft.parent_radius * view.scale(draft))


class Handle(StrEnum):
    PERIAPSIS = "periapsis"
    APOAPSIS = "apoapsis"
    BODY = "body"
    NONE = "none"


def hit_handle(draft: OrbitDraft, view: PreviewView, x: float, y: float, tol: float = 8.0) -> Handle:
    """The nearest handle within ``tol`` px (the body wins ties), else NONE."""
    best, best_d = Handle.NONE, tol
    for handle, (hx, hy) in (
        (Handle.BODY, body_px(draft, view)),
        (Handle.PERIAPSIS, periapsis_px(draft, view)),
        (Handle.APOAPSIS, apoapsis_px(draft, view)),
    ):
        d = math.hypot(x - hx, y - hy)
        if d <= best_d:
            best, best_d = handle, d
    return best


def drag(draft: OrbitDraft, view: PreviewView, handle: Handle, x: float, y: float) -> None:
    fx, fy = view.focus_px(draft)
    s = view.scale(draft)
    if handle is Handle.PERIAPSIS:
        draft.set_periapsis((fx - x) / s)
    elif handle is Handle.APOAPSIS:
        draft.set_apoapsis((x - fx) / s)
    elif handle is Handle.BODY:
        draft.set_angle("nu", math.atan2(y - fy, fx - x))
    else:
        draft.set_e(math.hypot(x - fx, y - fy) / (view.width / 2))
