"""Mutable state of the viewer app (no imgui, no GL)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from spacesim.app.orbit_draft import OrbitDraft
from spacesim.core.prediction import PredictedPath, Predictor
from spacesim.core.scenario import Scenario, dumps_scenario
from spacesim.render.camera import OrbitCamera
from spacesim.render.renderer import Ghost, RenderOptions
from spacesim.render.trails import Trails


class Pending(StrEnum):
    """An action waiting on the Unsaved changes prompt."""

    NEW = "new"
    OPEN = "open"
    QUIT = "quit"


@dataclass
class AppState:
    scenario: Scenario
    scenario_path: Path | None
    camera: OrbitCamera
    options: RenderOptions
    trails: Trails
    selected_id: int | None = None
    selected_belt: int | None = None  # a belt id; selecting a belt clears selected_id and vice versa
    ghost: Ghost | None = None  # draft orbit shown dashed while editing
    edit: OrbitDraft | None = None  # Inspector orbit edit in progress
    status: str = ""
    seen_events: int = 0  # how many of simulation.events have been reported
    dirty: bool = False  # edited since the last open / save / new / reset
    pending: Pending | None = None  # action held by the Unsaved changes prompt
    burn_draft: tuple[float, float, float] = (0.0, 0.0, 0.0)  # Burn now fields (m/s)
    prediction: Predictor | None = None  # trajectory prediction of the selected craft
    prediction_key: tuple | None = None  # what it was predicted from; a change restarts it
    prediction_shown: PredictedPath | None = None  # last finished path, kept while a refresh runs
    prediction_started: float = 0.0  # real time (perf_counter) of its start
    burn_draft_owner: tuple[int | None, int] | None = None  # (selected id, id(scenario)) it belongs to
    snapshot: str = ""  # scenario TOML text at the last clean point; "Reset to start" restores it

    def take_snapshot(self) -> None:
        self.snapshot = dumps_scenario(self.scenario)
        self.dirty = False

    def mark_dirty(self) -> None:
        self.dirty = True

    def sync_burn_draft(self) -> None:
        """Zero the Burn now draft when another craft is selected or another scenario installed."""
        owner = (self.selected_id, id(self.scenario))
        if owner != self.burn_draft_owner:
            if self.burn_draft_owner is not None:  # first call: adopt the draft as it is
                self.burn_draft = (0.0, 0.0, 0.0)
            self.burn_draft_owner = owner
