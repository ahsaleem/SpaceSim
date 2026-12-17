"""The Import satellites (TLE) modal: paste, file and CelesTrak sources."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from imgui_bundle import imgui
from imgui_bundle import portable_file_dialogs as pfd

from spacesim.app import tle_import
from spacesim.app.state import AppState
from spacesim.app.tle_import import CELESTRAK_GROUPS, MAX_IMPORT, FetchError
from spacesim.app.widgets import ERROR_COLOR
from spacesim.core.bodies import BodyKind
from spacesim.core.tle import parse_tle_text

POPUP = "Import satellites (TLE)"
MAX_FILE_BYTES = 5 * 1024 * 1024
TLE_FILTERS = ["TLE files (*.tle, *.txt)", "*.tle *.txt", "All files", "*"]
SHOWN_PROBLEMS = 8
TABS = ("Paste", "File", "CelesTrak")

_dlg: dict = {"request": False}
_generation = 0  # bumped on every open: a fetch from an earlier open is stale
# (generation, "ok" | "error", text or message), replaced whole by the fetch thread
_fetch_result: tuple[int, str, str] | None = None
_fetching = False
_parse_slot = tle_import.ResultSlot()  # owner ParseState; payload (text, records, errors)


def request_open() -> None:
    """Ask for the dialog to open (it opens from draw, in its own ID scope)."""
    _dlg["request"] = True


def _start_fetch(url: str, generation: int) -> None:
    """Download on a daemon thread; the result lands in _fetch_result in one assignment."""

    def work() -> None:
        global _fetch_result, _fetching
        try:
            result = (generation, "ok", tle_import.fetch_text(url))
        except FetchError as err:
            result = (generation, "error", str(err))
        except Exception as err:  # noqa: BLE001 - never leave the dialog stuck on "Fetching..."
            result = (generation, "error", f"Could not reach CelesTrak: {err}")
        _fetch_result = result
        _fetching = False

    global _fetching
    _fetching = True
    threading.Thread(target=work, name="celestrak-fetch", daemon=True).start()


def _take_fetch_result() -> None:
    """Apply a finished fetch if it belongs to this open of the dialog."""
    global _fetch_result
    result = _fetch_result
    if result is None:
        return
    _fetch_result = None
    outcome = tle_import.fetch_outcome(result, _generation)
    if outcome is None:
        return
    kind, payload = outcome
    if kind == "ok":
        _dlg["fetched"], _dlg["fetch_message"] = payload, ""
    else:
        _dlg["fetched"], _dlg["fetch_message"] = "", payload


def _planets(state: AppState) -> list[tuple[int, str]]:
    world = state.scenario.simulation.world
    return [(b.id, b.name) for b in world.bodies if b.kind is BodyKind.PLANET]


def _open(state: AppState) -> None:
    global _generation, _fetch_result
    _generation += 1
    _fetch_result = None
    world = state.scenario.simulation.world
    planets = _planets(state)
    parent = tle_import.default_parent(world)
    ids = [i for i, _ in planets]
    _dlg.update(
        scenario=state.scenario,
        paste="",
        file_text="",
        file_name="",
        file_message="",
        fetched="",
        fetch_message="",
        norad="25544",
        group=0,
        by_group=False,
        tab=0,
        parent_row=ids.index(parent) if parent in ids else 0,
        parser=tle_import.ParseState(),
    )
    imgui.open_popup(POPUP)


def _start_parse(parser: tle_import.ParseState, generation: int, text: str) -> None:
    """Parse on a daemon thread; the result lands in _parse_result in one assignment."""

    opened = _generation

    def work() -> None:
        try:
            records, errors = parse_tle_text(text)
        except Exception as err:  # noqa: BLE001 - "Checking..." must always resolve
            records, errors = [], [f"Could not read the text: {err}"]
        _parse_slot.post(parser, generation, text, records, errors, opened=opened)

    threading.Thread(target=work, name="tle-parse", daemon=True).start()


def _poll_parse(text: str) -> None:
    """Take a finished parse and start one when the debounce allows."""
    parser: tle_import.ParseState = _dlg["parser"]
    done = _parse_slot.take(parser)
    if done is not None:
        parser.accept(*done)
    generation = parser.update(text, time.perf_counter(), immediate=_dlg["tab"] != 0 or not text)
    if generation is not None:
        _start_parse(parser, generation, text)


def _read_file(path: Path) -> None:
    _dlg["file_name"], _dlg["file_text"] = path.name, ""
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            _dlg["file_message"] = "That file is over 5 MB, which is too large for a TLE list"
            return
        _dlg["file_text"] = path.read_text(encoding="utf-8", errors="replace")
        _dlg["file_message"] = ""
    except OSError as err:
        _dlg["file_message"] = f"Could not read the file: {err.strerror or err}"


def _paste_tab() -> str:
    _, _dlg["paste"] = imgui.input_text_multiline("##paste", _dlg["paste"], imgui.ImVec2(560, 160))
    return _dlg["paste"]


def _file_tab() -> str:
    if imgui.button("Choose file..."):
        picked = pfd.open_file("Import TLE file", str(Path.home()), TLE_FILTERS).result()
        if picked:
            _read_file(Path(picked[0]))
    if _dlg["file_name"]:
        imgui.same_line()
        imgui.text(_dlg["file_name"])
    if _dlg["file_message"]:
        imgui.text_colored(ERROR_COLOR, _dlg["file_message"])
    return _dlg["file_text"]


def _celestrak_tab() -> str:
    _, _dlg["by_group"] = imgui.checkbox("Use a group instead of a NORAD ID", _dlg["by_group"])
    groups = list(CELESTRAK_GROUPS)
    if _dlg["by_group"]:
        _, _dlg["group"] = imgui.combo("Group", _dlg["group"], groups)
    else:
        _, _dlg["norad"] = imgui.input_text("NORAD ID", _dlg["norad"])
    url, problem = None, ""
    if _dlg["by_group"]:
        url = tle_import.celestrak_url(group=CELESTRAK_GROUPS[groups[_dlg["group"]]])
    elif (norad := tle_import.parse_norad_id(_dlg["norad"])) is not None:
        url = tle_import.celestrak_url(norad_id=norad)
    else:
        problem = "NORAD ID must be a number"
    imgui.begin_disabled(_fetching or url is None)
    if imgui.button("Fetch") and url is not None:
        _dlg["fetched"], _dlg["fetch_message"] = "", ""
        _start_fetch(url, _generation)
    imgui.end_disabled()
    if _fetching:
        imgui.same_line()
        imgui.text("Fetching...")
    message = problem or _dlg["fetch_message"]
    if message:
        imgui.text_colored(ERROR_COLOR, message)
    return _dlg["fetched"]


def _draw_tabs() -> str:
    text = ""
    if imgui.begin_tab_bar("##tle_sources"):
        for row, (label, draw) in enumerate(zip(TABS, (_paste_tab, _file_tab, _celestrak_tab))):
            if imgui.begin_tab_item(label)[0]:
                _dlg["tab"] = row
                text = draw()
                imgui.end_tab_item()
        imgui.end_tab_bar()
    return text


def _source_text() -> str:
    return (_dlg["paste"], _dlg["file_text"], _dlg["fetched"])[_dlg["tab"]]


def draw(state: AppState) -> None:
    """Draw the Import satellites modal. Call once per frame from the top level of the GUI."""
    if _dlg["request"]:
        _dlg["request"] = False
        _open(state)
    opened, _ = imgui.begin_popup_modal(POPUP, None, imgui.WindowFlags_.always_auto_resize)
    if not opened:
        return
    if _dlg["scenario"] is not state.scenario:  # the scenario was replaced under the dialog
        imgui.close_current_popup()
        imgui.end_popup()
        return
    _take_fetch_result()
    _draw_tabs()
    _poll_parse(_source_text())
    parser: tle_import.ParseState = _dlg["parser"]
    records, errors = parser.result()
    imgui.separator()
    if parser.busy:
        imgui.text("Checking...")
    else:
        imgui.text(f"{len(records)} satellites ready, {len(errors)} problems")
    for line in errors[:SHOWN_PROBLEMS]:
        imgui.text_colored(ERROR_COLOR, line)
    if len(errors) > SHOWN_PROBLEMS:
        imgui.text_disabled(f"... and {len(errors) - SHOWN_PROBLEMS} more")
    if len(records) > MAX_IMPORT:
        imgui.text_colored(ERROR_COLOR, "Only the first 1,000 will be imported")
    planets = _planets(state)
    names = [n for _, n in planets]
    if planets:
        _, _dlg["parent_row"] = imgui.combo("Parent", min(_dlg["parent_row"], len(names) - 1), names)
    else:
        imgui.text_colored(ERROR_COLOR, "This scenario has no planet to orbit")
    sim = state.scenario.simulation
    parent = sim.world.get(planets[min(_dlg["parent_row"], len(planets) - 1)][0]) if planets else None
    imgui.text_wrapped(tle_import.physics_note(sim.perturbations, parent))
    if state.scenario.epoch is None:
        imgui.text_wrapped(
            "This scenario has no date yet. Importing sets it so that now is the first "
            "satellite's TLE epoch."
        )
    imgui.begin_disabled(parser.busy or not records or not planets)
    if imgui.button("Import") and planets and not parser.busy:
        parent_id = planets[min(_dlg["parent_row"], len(planets) - 1)][0]
        report = tle_import.import_records(state, records, parent_id)
        state.status = _summary(report)
        imgui.close_current_popup()
    imgui.end_disabled()
    imgui.same_line()
    if imgui.button("Cancel"):
        imgui.close_current_popup()
    imgui.end_popup()


def _summary(report: tle_import.ImportReport) -> str:
    text = f"Imported {len(report.added)} satellites"
    if report.skipped:
        text += f", skipped {report.skipped} over the limit"
    if report.errors:
        text += f", {len(report.errors)} failed"
    return text
