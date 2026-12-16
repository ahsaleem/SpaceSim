"""File menu actions backed by native dialogs (modal OS dialogs, so call them from a handler)."""

from __future__ import annotations

from pathlib import Path

from imgui_bundle import portable_file_dialogs as pfd

from spacesim.app import commands, session
from spacesim.app.state import AppState
from spacesim.paths import SCENARIO_DIR

TOML_FILTERS = ["Scenario files (*.toml)", "*.toml", "All files", "*"]


def _start_dir(state: AppState) -> str:
    return str(state.scenario_path.parent) if state.scenario_path else str(SCENARIO_DIR)


def open_dialog(state: AppState) -> None:
    picked = pfd.open_file("Open scenario", _start_dir(state), TOML_FILTERS).result()
    if picked:
        commands.open_scenario(state, Path(picked[0]))


def save_as_dialog(state: AppState) -> None:
    default = str(state.scenario_path or Path(_start_dir(state)) / "scenario.toml")
    picked = pfd.save_file("Save scenario", default, TOML_FILTERS).result()
    if picked:
        _save(state, Path(picked))


def save(state: AppState) -> None:
    """Save to the current file; behave as Save As when there is none or it is a bundled file."""
    if state.scenario_path is None or session.is_bundled(state.scenario_path):
        save_as_dialog(state)
    else:
        _save(state, state.scenario_path)


def _save(state: AppState, path: Path) -> None:
    try:
        commands.save_scenario_as(state, path)
    except OSError as err:
        state.status = f"Could not save {path.name}: {err}"
