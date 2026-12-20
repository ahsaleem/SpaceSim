"""Comet tail geometry (pure NumPy): which way the tail points, how long, and the ribbons."""

from __future__ import annotations

import numpy as np

from spacesim.core.bodies import BodyKind
from spacesim.core.world import World

AU = 1.495978707e11
SEGMENTS = 24  # per ribbon; each ribbon is 2 * SEGMENTS vertices (a triangle strip)
MAX_TAIL = 1e11  # m
TAIL_CUTOFF_AU = 5.0
DUST_WIDTH_SCALE = 2.0
DUST_CURVE = 0.35  # sideways bend of the dust tail, as a fraction of its length, against the motion
ION_COLOR = (0.5, 0.7, 1.0)
DUST_COLOR = (1.0, 0.85, 0.55)


def _unit(v: np.ndarray) -> np.ndarray | None:
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n <= 0.0:
        return None
    return v / n


def star_weights(world: World, comet_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """(star rows, offsets from star to comet, flux weights mass/r^2), or None with no usable star.

    A star exactly at the comet's position (r = 0) is skipped rather than given infinite weight.
    """
    row = world.index_of(comet_id)
    rows = [
        i
        for i, b in enumerate(world.bodies)
        if i != row and (b.kind is BodyKind.STAR or b.emits_light)
    ]
    if not rows:
        return None
    rows_a = np.asarray(rows)
    offsets = world.pos[row] - world.pos[rows_a]
    r2 = np.sum(offsets**2, axis=1)
    mass = np.array([world.bodies[i].mass for i in rows], dtype=float)
    keep = (r2 > 0.0) & np.isfinite(r2)
    if not keep.any():
        return None
    rows_a, offsets, r2, mass = rows_a[keep], offsets[keep], r2[keep], mass[keep]
    return rows_a, offsets, mass / r2


def anti_star_direction(world: World, comet_id: int) -> np.ndarray | None:
    """Unit vector pointing away from the stars, each weighted by mass / r^2, or None."""
    sw = star_weights(world, comet_id)
    if sw is None:
        return None
    _rows, offsets, w = sw
    away = offsets / np.linalg.norm(offsets, axis=1)[:, None]
    return _unit((away * w[:, None]).sum(axis=0))


def dominant_star_distance(world: World, comet_id: int) -> float | None:
    """Distance from the comet to the star with the largest flux weight, or None."""
    sw = star_weights(world, comet_id)
    if sw is None:
        return None
    _rows, offsets, w = sw
    return float(np.linalg.norm(offsets[int(np.argmax(w))]))


def tail_length(r_star: float) -> float:
    """min(0.3 r, 1e11 m) * min(1, (1 AU / r)^2); zero beyond 5 AU or for a non-positive r."""
    if not np.isfinite(r_star) or r_star <= 0.0 or r_star > TAIL_CUTOFF_AU * AU:
        return 0.0
    return min(0.3 * r_star, MAX_TAIL) * min(1.0, (AU / r_star) ** 2)


def tail_brightness(r_star: float) -> float:
    """Overall tail alpha: grows toward the star as 1/r^2, capped, with a faint floor."""
    if not np.isfinite(r_star) or r_star <= 0.0:
        return 0.0
    return float(min(1.0, max(0.15, 0.6 * (AU / r_star) ** 2)))


def tail_fade() -> np.ndarray:
    """Per-vertex alpha for a ribbon: 1 at the head, 0 at the tip (both vertices of a pair alike)."""
    t = np.linspace(0.0, 1.0, SEGMENTS)
    return np.repeat(1.0 - t, 2)


def _ribbon(spine: np.ndarray, half_widths: np.ndarray, eye: np.ndarray) -> np.ndarray:
    """A triangle strip along `spine` (N, 3), widened sideways and facing the camera."""
    tangent = np.gradient(spine, axis=0)
    out = np.empty((2 * len(spine), 3))
    for k in range(len(spine)):
        tan = _unit(tangent[k])
        if tan is None:
            tan = np.array([1.0, 0.0, 0.0])
        side = _unit(np.cross(tan, eye - spine[k]))
        if side is None or float(np.linalg.norm(np.cross(tan, eye - spine[k]))) < 1e-9 * max(
            1.0, float(np.linalg.norm(eye - spine[k]))
        ):  # the eye sits on the tail axis: any perpendicular will do
            helper = np.array([0.0, 0.0, 1.0]) if abs(tan[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
            side = _unit(np.cross(tan, helper))
        out[2 * k] = spine[k] + side * half_widths[k]
        out[2 * k + 1] = spine[k] - side * half_widths[k]
    return out


def tail_ribbons(
    pos, vel, anti_star, length: float, camera_eye, width: float
) -> tuple[np.ndarray, np.ndarray]:
    """(ion, dust) strips, each (2 * SEGMENTS, 3), in the frame `pos` and `camera_eye` share.

    The ion tail is straight along `anti_star`; the dust tail is wider and bends back against the
    comet's motion. `width` is the ion half-width at the head. Finite for any input, including a
    zero velocity, a zero length, or an eye on the axis. Pair with tail_fade() for the alpha.
    """
    pos = np.asarray(pos, dtype=np.float64)
    eye = np.asarray(camera_eye, dtype=np.float64)
    axis = _unit(np.asarray(anti_star, dtype=np.float64))
    if axis is None or not np.isfinite(length) or length <= 0.0:
        degenerate = np.tile(pos, (2 * SEGMENTS, 1))
        return degenerate, degenerate.copy()
    t = np.linspace(0.0, 1.0, SEGMENTS)[:, None]

    ion_spine = pos + axis * (length * t)
    ion = _ribbon(ion_spine, width * (1.0 - 0.7 * t[:, 0]), eye)

    bend = np.zeros(3)
    v = np.asarray(vel, dtype=np.float64)
    v_perp = v - axis * float(v @ axis)
    unit_perp = _unit(v_perp)
    if unit_perp is not None:
        bend = -unit_perp
    dust_spine = pos + length * (axis * t + DUST_CURVE * bend * t**2)
    dust = _ribbon(dust_spine, DUST_WIDTH_SCALE * width * (0.4 + 0.6 * t[:, 0]), eye)
    return ion, dust
