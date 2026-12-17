"""TLE import: URLs, fetching (fake opener, no network) and adding satellites."""

from __future__ import annotations

import io
import math
import urllib.error
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from spacesim.app import tle_import
from spacesim.app.state import AppState
from spacesim.app.tle_import import (
    FetchError,
    celestrak_url,
    default_parent,
    fetch_text,
    import_records,
)
from spacesim.core.bodies import Body, BodyKind
from spacesim.core.scenario import load_scenario
from spacesim.core.tle import OBLIQUITY_J2000, parse_tle_text, tle_epoch
from spacesim.core.world import World
from spacesim.paths import SCENARIO_DIR
from spacesim.render.camera import OrbitCamera
from spacesim.render.renderer import RenderOptions
from spacesim.render.trails import Trails

ISS = (
    "ISS (ZARYA)\n"
    "1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927\n"
    "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537\n"
)


def _state() -> AppState:
    path = SCENARIO_DIR / "earth_moon.toml"
    s = AppState(load_scenario(path), Path(path), OrbitCamera(), RenderOptions(), Trails())
    s.take_snapshot()
    return s


def _iss():
    recs, errs = parse_tle_text(ISS)
    assert not errs
    return recs


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _opener(body: str):
    def opener(request, timeout):
        assert request.get_header("User-agent") == "SpaceSim"
        return _Resp(body.encode())

    return opener


def test_celestrak_url_forms():
    assert celestrak_url(norad_id=25544) == (
        "https://celestrak.org/NORAD/elements/gp.php?CATNR=25544&FORMAT=tle"
    )
    assert celestrak_url(group="stations") == (
        "https://celestrak.org/NORAD/elements/gp.php?GROUP=stations&FORMAT=tle"
    )


def test_celestrak_url_needs_exactly_one():
    with pytest.raises(ValueError):
        celestrak_url()
    with pytest.raises(ValueError):
        celestrak_url(norad_id=1, group="gps-ops")


def test_fetch_text_returns_body():
    assert fetch_text("http://x", opener=_opener(ISS)) == ISS


def test_fetch_text_offline_is_readable_error():
    def opener(request, timeout):
        raise urllib.error.URLError("no route")

    with pytest.raises(FetchError, match="Could not reach CelesTrak: no route"):
        fetch_text("http://x", opener=opener)


def test_fetch_text_http_error():
    def opener(request, timeout):
        raise urllib.error.HTTPError("http://x", 503, "Service Unavailable", {}, None)

    with pytest.raises(FetchError, match="Could not reach CelesTrak: HTTP 503"):
        fetch_text("http://x", opener=opener)


def test_fetch_text_timeout():
    def opener(request, timeout):
        raise TimeoutError("timed out")

    with pytest.raises(FetchError, match="timed out"):
        fetch_text("http://x", opener=opener)


def test_fetch_text_no_gp_data():
    with pytest.raises(FetchError, match="no satellites for that query"):
        fetch_text("http://x", opener=_opener("No GP data found"))


def test_import_adds_satellites_around_earth():
    s = _state()
    world = s.scenario.simulation.world
    earth = world.find("Earth")
    assert s.scenario.epoch is None
    report = import_records(s, _iss(), earth.id)
    assert report.epoch_set and len(report.added) == 1 and not report.errors
    body = world.get(report.added[0])
    assert body.kind is BodyKind.SATELLITE and body.parent_id == earth.id
    rel = world.pos[world.index_of(body.id)] - world.pos[world.index_of(earth.id)]
    assert 6.6e6 < np.linalg.norm(rel) < 6.8e6
    assert s.dirty
    assert s.scenario.epoch.year == 2008 and s.scenario.epoch.tzinfo is not None


def test_import_keeps_existing_epoch():
    s = _state()
    epoch = datetime(2008, 9, 20, 12, 0, tzinfo=UTC)
    s.scenario.epoch = epoch
    report = import_records(s, _iss(), s.scenario.simulation.world.find("Earth").id)
    assert not report.epoch_set and s.scenario.epoch == epoch


def test_import_epoch_accounts_for_world_time():
    s = _state()
    world = s.scenario.simulation.world
    world.time = 1000.0
    import_records(s, _iss(), world.find("Earth").id)
    got = s.scenario.epoch.timestamp() + 1000.0
    assert got == pytest.approx(tle_epoch(_iss()[0]).timestamp())


def test_import_ecliptic_rotates():
    eq, ec = _state(), _state()
    ec.scenario.frame = "ecliptic"
    when = datetime(2008, 9, 20, 12, 0, tzinfo=UTC)
    eq.scenario.epoch = ec.scenario.epoch = when
    rel = []
    for s in (eq, ec):
        w = s.scenario.simulation.world
        earth = w.find("Earth")
        rep = import_records(s, _iss(), earth.id)
        rel.append(w.pos[w.index_of(rep.added[0])] - w.pos[w.index_of(earth.id)])
    c, sn = math.cos(OBLIQUITY_J2000), math.sin(OBLIQUITY_J2000)
    x, y, z = rel[0]
    expected = np.array([x, c * y + sn * z, -sn * y + c * z])
    assert np.allclose(rel[1], expected, rtol=1e-9, atol=1e-3)


def test_import_adds_parent_velocity():
    s = _state()
    w = s.scenario.simulation.world
    earth = w.find("Earth")
    rep = import_records(s, _iss(), earth.id)
    rel_v = w.vel[w.index_of(rep.added[0])] - w.vel[w.index_of(earth.id)]
    assert 7e3 < np.linalg.norm(rel_v) < 8e3


def test_import_caps_at_max(monkeypatch):
    monkeypatch.setattr(tle_import, "MAX_IMPORT", 2)
    s = _state()
    rec = _iss()[0]
    report = import_records(s, [rec, rec, rec], s.scenario.simulation.world.find("Earth").id)
    assert report.skipped == 1 and len(report.added) == 2


def test_import_unique_names():
    s = _state()
    earth = s.scenario.simulation.world.find("Earth").id
    import_records(s, _iss(), earth)
    import_records(s, _iss(), earth)
    names = [b.name for b in s.scenario.simulation.world.bodies]
    assert names.count("ISS (ZARYA)") == 1 and "ISS (ZARYA) 2" in names


def test_import_empty_leaves_epoch_alone():
    s = _state()
    report = import_records(s, [], s.scenario.simulation.world.find("Earth").id)
    assert report.added == [] and s.scenario.epoch is None and not report.epoch_set
    assert not s.dirty


def test_import_collects_propagation_errors():
    s = _state()
    s.scenario.epoch = datetime(2008, 9, 20, tzinfo=UTC)
    rec = _iss()[0]
    s.scenario.simulation.world.time = 1e12  # far past the date range
    report = import_records(s, [rec], s.scenario.simulation.world.find("Earth").id)
    assert report.added == [] and len(report.errors) == 1


def test_import_many_is_fast():
    import time

    s = _state()
    rec = _iss()[0]
    t0 = time.perf_counter()
    report = import_records(s, [rec] * 1000, s.scenario.simulation.world.find("Earth").id)
    assert len(report.added) == 1000
    assert time.perf_counter() - t0 < 2.0


def test_default_parent_prefers_earth_then_planet_then_none():
    w = World()
    assert default_parent(w) is None
    w.add(Body("Sun", "star", 2e30, 7e8), [0, 0, 0], [0, 0, 0])
    assert default_parent(w) is None
    mars = w.add(Body("Mars", "planet", 6e23, 3e6), [1e11, 0, 0], [0, 0, 0])
    assert default_parent(w) == mars
    earth = w.add(Body("Earth", "planet", 6e24, 6e6), [2e11, 0, 0], [0, 0, 0])
    assert default_parent(w) == earth


def test_overflow_leaves_epoch_and_dirty_untouched():
    s = _state()
    world = s.scenario.simulation.world
    world.time = 1e17  # seconds: epoch subtraction leaves the calendar
    report = import_records(s, _iss(), world.find("Earth").id)
    assert report.added == [] and len(report.errors) == 1
    assert "calendar" in report.errors[0]
    assert s.scenario.epoch is None and not s.dirty and not report.epoch_set


def test_overflow_with_existing_epoch_is_an_error():
    s = _state()
    s.scenario.epoch = datetime(2008, 9, 20, tzinfo=UTC)
    s.scenario.simulation.world.time = 1e17
    report = import_records(s, _iss(), s.scenario.simulation.world.find("Earth").id)
    assert report.added == [] and report.errors and not s.dirty


def test_parse_norad_id_validation():
    from spacesim.app.tle_import import parse_norad_id

    assert parse_norad_id(" 25544 ") == 25544
    assert parse_norad_id("9" * 5000) is None
    assert parse_norad_id("1234567890") is None
    assert parse_norad_id("") is None and parse_norad_id("12a") is None
    assert parse_norad_id("\u0663") is None  # non-ASCII digit


def test_debounce_waits_then_parses():
    from spacesim.app.tle_import import PARSE_DEBOUNCE, ParseState

    p = ParseState()
    assert p.update("abc", 10.0) is None
    assert p.update("abc", 10.0 + PARSE_DEBOUNCE - 0.05) is None
    assert p.update("abc", 10.0 + PARSE_DEBOUNCE) is not None
    assert p.update("abc", 11.0) is None  # already started for this text
    assert p.busy


def test_debounce_restarts_on_each_edit():
    from spacesim.app.tle_import import ParseState

    p = ParseState()
    p.update("a", 0.0)
    p.update("ab", 0.25)
    assert p.update("ab", 0.4) is None  # 0.15 s since the last edit
    assert p.update("ab", 0.56) is not None


def test_immediate_parse_skips_debounce():
    from spacesim.app.tle_import import ParseState

    assert ParseState().update("file text", 0.0, immediate=True) is not None


def test_stale_parse_result_is_ignored():
    from spacesim.app.tle_import import ParseState

    p = ParseState()
    gen = p.update("old", 0.0, immediate=True)
    p.update("new", 1.0)  # the text changed while the worker ran
    assert not p.accept(gen, "old", _iss(), [])
    assert p.busy and p.result() == ([], [])
    gen2 = p.update("new", 2.0)
    assert p.accept(gen2, "new", _iss(), ["x"])
    assert not p.busy and p.result()[1] == ["x"]


def test_real_worker_result_is_accepted():
    import threading

    from spacesim.app.tle_import import ParseState

    p = ParseState()
    gen = p.update(ISS, 0.0, immediate=True)
    out = []
    t = threading.Thread(target=lambda: out.append(parse_tle_text(ISS)), daemon=True)
    t.start()
    t.join(timeout=10)
    assert not t.is_alive()
    assert p.accept(gen, ISS, *out[0])
    assert len(p.result()[0]) == 1


def test_stale_fetch_generation_is_ignored():
    from spacesim.app.tle_import import fetch_outcome

    assert fetch_outcome((3, "ok", "text"), 3) == ("ok", "text")
    assert fetch_outcome((2, "ok", "text"), 3) is None
    assert fetch_outcome(None, 3) is None


def test_result_slot_keeps_newest_generation():
    slot = tle_import.ResultSlot()
    owner = object()
    assert slot.post(owner, 2, "new")
    assert not slot.post(owner, 1, "old")  # a stale worker finishing late
    assert slot.take(owner) == (2, "new")
    assert slot.take(owner) is None


def test_result_slot_newer_replaces_older_and_ignores_other_owner():
    slot = tle_import.ResultSlot()
    a, b = object(), object()
    assert slot.post(a, 1, "x") and slot.post(a, 3, "y")
    assert slot.take(b) is None  # another dialog open's result is not ours
    assert slot.take(a) == (3, "y")


def test_failing_parse_worker_still_resolves_checking(monkeypatch):
    import time

    from spacesim.app import tle_dialog

    def boom(text):
        raise RuntimeError("boom")

    monkeypatch.setattr(tle_dialog, "parse_tle_text", boom)
    parser = tle_import.ParseState()
    gen = parser.update("abc", 0.0, immediate=True)
    tle_dialog._start_parse(parser, gen, "abc")
    done = None
    for _ in range(200):
        done = tle_dialog._parse_slot.take(parser)
        if done is not None:
            break
        time.sleep(0.01)
    assert done is not None
    assert parser.accept(*done)
    assert not parser.busy and "boom" in parser.result()[1][0]


def test_result_slot_older_dialog_open_never_replaces_newer():
    slot = tle_import.ResultSlot()
    old, new = object(), object()
    assert slot.post(new, 1, "current", opened=2)
    assert not slot.post(old, 9, "slow, earlier open", opened=1)
    assert slot.take(new) == (1, "current")
    assert slot.post(old, 1, "x", opened=1) and slot.post(new, 1, "y", opened=2)
    assert slot.take(old) is None and slot.take(new) == (1, "y")


def test_import_sets_drag():
    from spacesim.core.tle import tle_drag

    s = _state()
    recs = _iss()
    rep = import_records(s, recs, default_parent(s.scenario.simulation.world))
    world = s.scenario.simulation.world
    assert world.bodies[world.index_of(rep.added[0])].drag == tle_drag(recs[0])


def test_import_huge_bstar_does_not_abort_import(monkeypatch):
    from types import SimpleNamespace

    from spacesim.core import tle
    from spacesim.core.bodies import MAX_DRAG
    from spacesim.core.tle import TleRecord

    rec = _iss()[0]
    huge = TleRecord("HUGE", rec.line1, rec.line2)
    real_drag = tle.tle_drag

    def drag(r):  # SGP4 cannot propagate a huge B*, so fake only the B* read
        if r.name != "HUGE":
            return real_drag(r)
        with monkeypatch.context() as m:
            m.setattr(tle, "_satrec", lambda _r: SimpleNamespace(bstar=1e3))
            return real_drag(r)

    monkeypatch.setattr(tle_import, "tle_drag", drag)
    s = _state()
    rep = import_records(s, [rec, huge], default_parent(s.scenario.simulation.world))
    world = s.scenario.simulation.world
    assert len(rep.added) == 2 and rep.errors == []
    assert world.bodies[world.index_of(rep.added[1])].drag == MAX_DRAG


PLAIN_NOTE = (
    "Imported satellites follow plain gravity here (Drag and J2 is off or this body has "
    "neither), so they drift from their real positions over days."
)


def test_physics_note_depends_on_switch_and_parent():
    from spacesim.app.tle_import import physics_note

    earth = Body("Earth", BodyKind.PLANET, 5.97e24, 6.371e6, j2=1.08263e-3, atmosphere=True)
    round_dry = Body("Rock", BodyKind.PLANET, 5.97e24, 6.371e6)
    only_air = Body("Air", BodyKind.PLANET, 5.97e24, 6.371e6, atmosphere=True)
    assert physics_note(False, earth) == PLAIN_NOTE
    assert physics_note(True, round_dry) == PLAIN_NOTE
    assert physics_note(True, None) == PLAIN_NOTE
    on = physics_note(True, earth)
    assert "J2" in on and "atmosphere" in on and "plain gravity" not in on
    air = physics_note(True, only_air)
    assert "atmosphere" in air and "J2" not in air
    assert all(ord(c) < 128 for c in on + air + PLAIN_NOTE)
