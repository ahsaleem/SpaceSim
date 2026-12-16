"""Light selection in world space (pure; the renderer converts the result to view space)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

import numpy as np

from spacesim.core.bodies import BodyKind
from spacesim.core.world import World

if TYPE_CHECKING:
    from spacesim.render.renderer import RenderOptions

MAX_LIGHTS = 4

COLOR_TEMPERATURES: dict[str, tuple[float, float, float]] = {
    "2000 K": (1.0, 0.6, 0.3),
    "3000 K": (1.0, 0.85, 0.6),
    "5500 K": (1.0, 1.0, 1.0),
    "7000 K": (0.7, 0.8, 1.0),
}


class LightMode(StrEnum):
    STARS = "stars"
    HEADLIGHT = "headlight"
    FIXED = "fixed"


@dataclass
class Light:
    """A point light (position set) or a directional light (direction set, toward the light)."""

    position: np.ndarray | None
    direction: np.ndarray | None
    color: np.ndarray


def _directional(direction, color: np.ndarray) -> Light:
    d = np.asarray(direction, dtype=float)
    n = np.linalg.norm(d)
    d = d / n if n > 0 else np.array([1.0, 0.0, 0.0])
    return Light(None, d, color)


def select_lights(
    world: World, target_pos: np.ndarray, camera_dir: np.ndarray, options: RenderOptions
) -> list[Light]:
    """The lights to shade with. `camera_dir` points from the eye toward the target."""
    tint = np.asarray(options.light_color, dtype=float) * options.light_intensity
    if options.light_mode is LightMode.HEADLIGHT:
        return [_directional(-np.asarray(camera_dir, dtype=float), tint)]
    if options.light_mode is LightMode.FIXED:
        return [_directional(options.fixed_direction, tint)]

    emitters = [
        i for i, b in enumerate(world.bodies) if b.kind is BodyKind.STAR or b.emits_light
    ]
    if not emitters:
        return [_directional([1.0, 0.0, 0.0], tint)]
    d2 = np.sum((world.pos[emitters] - np.asarray(target_pos, dtype=float)) ** 2, axis=1)
    mass = np.array([world.bodies[i].mass for i in emitters], dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        strength = np.where(d2 > 0, mass / d2, np.inf)
    order = np.argsort(-strength, kind="stable")[:MAX_LIGHTS]
    return [
        Light(
            world.pos[emitters[k]].astype(float).copy(),
            None,
            np.asarray(world.bodies[emitters[k]].color, dtype=float) * tint,
        )
        for k in order
    ]
