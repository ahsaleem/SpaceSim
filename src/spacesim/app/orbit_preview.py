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
    # (scale, focus_x, focus_y) captured by freeze(): the mapping stays put while a handle is held
    _frozen: tuple[float, float, float] | None = None

    def freeze(self, draft: OrbitDraft) -> None:
        """Pin the px<->metre mapping (call on press) so the cursor and handle stay together."""
        self._frozen = None
        self._frozen = (self.scale(draft), *self.focus_px(draft))

    def unfreeze(self) -> None:
        self._frozen = None

    def scale(self, draft: OrbitDraft) -> float:
        """Pixels per metre: the whole ellipse (2a by 2b) fills 90 % of the tighter axis at zoom 1."""
        if self._frozen is not None:
            return self._frozen[0]
        b = draft.a * math.sqrt(max(1.0 - draft.e**2, 1e-12))
        return FIT_FRACTION * min(self.width / (2 * draft.a), self.height / (2 * b)) * self.zoom

    def focus_px(self, draft: OrbitDraft) -> tuple[float, float]:
        """The ellipse is centred on the canvas, so the focus sits left of centre by a*e."""
        if self._frozen is not None:
            return self._frozen[1], self._frozen[2]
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


def _near_polyline(pts: np.ndarray, x: float, y: float, tol: float) -> bool:
    """Whether (x, y) is within ``tol`` px of the closed polyline ``pts``."""
    p = np.array([x, y])
    a, b = pts, np.roll(pts, -1, axis=0)
    ab = b - a
    t = np.clip(((p - a) * ab).sum(axis=1) / np.maximum((ab * ab).sum(axis=1), 1e-12), 0.0, 1.0)
    return bool((np.hypot(*(a + t[:, None] * ab - p).T) <= tol).any())


def hit_handle(draft: OrbitDraft, view: PreviewView, x: float, y: float, tol: float = 8.0) -> Handle:
    """Periapsis, then apoapsis, then the body (its marker or anywhere on the ellipse)."""
    for handle, (hx, hy) in (
        (Handle.PERIAPSIS, periapsis_px(draft, view)),
        (Handle.APOAPSIS, apoapsis_px(draft, view)),
    ):
        if math.hypot(x - hx, y - hy) <= tol:
            return handle
    bx, by = body_px(draft, view)
    if math.hypot(x - bx, y - by) <= tol or _near_polyline(ellipse_px(draft, view), x, y, tol):
        return Handle.BODY
    return Handle.NONE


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
        draft.set_e(math.hypot(x - fx, y - fy) / (draft.a * s))
