"""Level of detail for asteroid belts (pure maths, no GL)."""

from __future__ import annotations

import numpy as np

ROCKS_FULL_PX = 600.0  # rocks fully drawn at or above this projected diameter
ROCKS_NONE_PX = 200.0  # only the band at or below it; linear crossfade in between


def rock_alpha(projected_diameter_px: float) -> float:
    """1 when the belt looks big, 0 when it is small; the band's alpha is 1 minus this."""
    t = (projected_diameter_px - ROCKS_NONE_PX) / (ROCKS_FULL_PX - ROCKS_NONE_PX)
    return float(min(1.0, max(0.0, t)))


def belt_projected_diameter(
    belt_centre: np.ndarray, outer: float, view: np.ndarray, proj: np.ndarray, h: int
) -> float:
    """Pixel diameter of a sphere of radius `outer` at `belt_centre` (render space).

    Uses the distance to the centre, so it is stable when the belt is beside or behind the eye,
    and grows without bound as the camera moves into the belt.
    """
    v = view @ np.append(np.asarray(belt_centre, dtype=np.float64), 1.0)
    dist = max(float(np.linalg.norm(v[:3])), 1e-9)
    return float(outer * proj[1, 1] * h / dist)
