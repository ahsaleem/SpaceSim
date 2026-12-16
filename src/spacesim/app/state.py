"""Mutable state of the viewer app (no imgui, no GL)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from spacesim.core.scenario import Scenario
from spacesim.render.camera import OrbitCamera
from spacesim.render.renderer import RenderOptions
from spacesim.render.trails import Trails


@dataclass
class AppState:
    scenario: Scenario
    scenario_path: Path | None
    camera: OrbitCamera
    options: RenderOptions
    trails: Trails
    selected_id: int | None = None
    status: str = ""
    seen_events: int = 0  # how many of simulation.events have been reported
