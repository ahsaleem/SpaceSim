"""File menu actions backed by native dialogs (modal OS dialogs, so call them from a handler)."""

from __future__ import annotations

from pathlib import Path

from imgui_bundle import hello_imgui
from imgui_bundle import portable_file_dialogs as pfd

from spacesim.app import commands, session
from spacesim.app.state import AppState, Pending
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


_quit = {"approved": False}


def quit_approved() -> bool:
    """True once a quit was confirmed (or needed no confirmation); lets the window really close."""
    return _quit["approved"]


def perform(state: AppState, action: Pending) -> None:
    """Run a New / Open / Quit action that has been cleared to run."""
    if action is Pending.NEW:
        from spacesim.app import new_sim_dialog  # imported here: it imports this module

        new_sim_dialog.request_new()
    elif action is Pending.OPEN:
        open_dialog(state)
    else:
        _quit["approved"] = True
        hello_imgui.get_runner_params().app_shall_exit = True


def act(state: AppState, action: Pending) -> None:
    """Menu / shortcut entry: ask about unsaved changes first, then perform."""
    if session.request(state, action):
        perform(state, action)
