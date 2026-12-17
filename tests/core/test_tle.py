"""TLE parsing and SGP4 states."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from sgp4.api import Satrec

from spacesim.core.tle import (
    OBLIQUITY_J2000,
    TleError,
    equatorial_to_ecliptic,
    parse_tle_text,
    tle_epoch,
    tle_state,
)

L0 = "ISS (ZARYA)"
L1 = "1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927"
L2 = "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537"
ISS = f"{L0}\n{L1}\n{L2}\n"


def _iss():
    recs, errs = parse_tle_text(ISS)
    assert not errs
    return recs[0]


def test_parse_three_line_set():
    recs, errs = parse_tle_text(ISS)
    assert errs == []
    assert len(recs) == 1
    assert recs[0].name == "ISS (ZARYA)"
    assert recs[0].norad_id == 25544


def test_parse_two_line_sets_many_at_once():
    text = f"{L1}\r\n{L2}\r\n\r\n{L1}  \r\n{L2}   \r\n"
    recs, errs = parse_tle_text(text)
    assert errs == []
    assert [r.name for r in recs] == ["NORAD 25544", "NORAD 25544"]


def test_bad_checksum_reported_and_others_kept():
    bad = L1[:20] + "9" + L1[21:]
    text = f"{ISS}X\n{bad}\n{L2}\n{ISS}"
    recs, errs = parse_tle_text(text)
    assert len(recs) == 2
    assert len(errs) == 1
    assert errs[0].startswith("line ")


def test_truncated_and_mismatched_ids_reported():
    recs, errs = parse_tle_text(f"{L1[:50]}\n{L2}\n")
    assert recs == [] and len(errs) >= 1
    assert all(e.startswith("line ") for e in errs)
    # Different catalogue number on line 2, with its checksum fixed up.
    body = L2[:2] + "25545" + L2[7:68]
    total = sum(int(c) if c.isdigit() else (1 if c == "-" else 0) for c in body)
    l2 = body + str(total % 10)
    recs, errs = parse_tle_text(f"{L1}\n{l2}\n{ISS}")
    assert len(recs) == 1
    assert len(errs) == 1 and errs[0].startswith("line ")


def test_garbage_text_gives_errors_not_exceptions():
    junk = np.random.default_rng(1).bytes(2000).decode("utf-8", errors="replace")
    recs, errs = parse_tle_text(junk)
    assert isinstance(recs, list) and isinstance(errs, list)
    assert parse_tle_text("") == ([], [])


def test_tle_epoch():
    ep = tle_epoch(_iss())
    assert ep.tzinfo is not None
    want = datetime(2008, 9, 20, 12, 25, 40, tzinfo=UTC)
    assert abs((ep - want).total_seconds()) < 1.0


def test_tle_state_at_epoch_is_low_earth_orbit():
    rec = _iss()
    r, v = tle_state(rec, tle_epoch(rec))
    assert 6.6e6 < np.linalg.norm(r) < 6.8e6
    assert 7.6e3 < np.linalg.norm(v) < 7.8e3


def test_naive_datetime_treated_as_utc():
    rec = _iss()
    ep = tle_epoch(rec)
    r1, _ = tle_state(rec, ep)
    r2, _ = tle_state(rec, ep.replace(tzinfo=None))
    assert np.allclose(r1, r2)


def test_decayed_propagation_raises_tle_error(monkeypatch):
    rec = _iss()
    monkeypatch.setattr(Satrec, "sgp4", lambda self, jd, fr: (6, (0, 0, 0), (0, 0, 0)))
    with pytest.raises(TleError, match="ISS \\(ZARYA\\): satellite has decayed"):
        tle_state(rec, tle_epoch(rec) + timedelta(days=7300))


def test_equatorial_to_ecliptic_rotates_pole():
    out = equatorial_to_ecliptic(np.array([0.0, 0.0, 1.0]))
    assert np.allclose(out, [0.0, np.sin(OBLIQUITY_J2000), np.cos(OBLIQUITY_J2000)])
    assert np.allclose(equatorial_to_ecliptic(np.array([1.0, 0.0, 0.0])), [1, 0, 0])


def _fix_checksum(line: str) -> str:
    body = line[:68]
    total = sum(int(c) if c in "0123456789" else (1 if c == "-" else 0) for c in body)
    return body + str(total % 10) + line[69:]


@pytest.mark.parametrize("where", ["body", "checksum", "catalogue"])
def test_non_ascii_digit_gives_error_not_exception(where):
    l1 = L1
    if where == "body":
        l1 = L1[:30] + "\u00b2" + L1[31:]
    elif where == "checksum":
        l1 = L1[:68] + "\u00b2"
    else:
        l1 = L1[:2] + "\u00b2" + L1[3:]
    recs, errs = parse_tle_text(f"{l1}\n{L2}\n{ISS}")
    assert len(recs) == 1
    assert len(errs) == 1 and errs[0].startswith("line ")


def _with_checksum(line: str) -> str:
    total = sum(int(c) if c.isdigit() else (1 if c == "-" else 0) for c in line[:68])
    return line[:68] + str(total % 10)


def test_pre_1970_epoch_does_not_raise():
    # Vanguard 1-style element set with a 1965 epoch (negative Unix time: OSError on Windows)
    l1 = _with_checksum("1 00005U 58002B   65001.50000000  .00000023  00000-0  28098-4 0  4753")
    l2 = _with_checksum("2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667")
    recs, errs = parse_tle_text(f"VANGUARD 1\n{l1}\n{l2}\n")
    assert errs == []
    assert tle_epoch(recs[0]) == datetime(1965, 1, 1, 12, tzinfo=UTC)


def _with_bstar(bstar_field: str):
    """The ISS fixture with line 1's B* field replaced and its checksum fixed."""
    from spacesim.core.tle import TleRecord, _checksum

    body = L1[:53] + bstar_field + L1[61:68]
    return TleRecord("X", body + str(_checksum(body + "0")), L2)


def test_tle_drag_from_positive_bstar():
    from spacesim.core.tle import tle_drag

    assert tle_drag(_with_bstar(" 10000-3")) == pytest.approx(2e-4 / 0.15696615)


def test_tle_drag_default_for_nonpositive_bstar():
    from spacesim.core.tle import tle_drag

    assert tle_drag(_iss()) == 0.01


def test_tle_drag_caps_huge_bstar():
    from spacesim.core.bodies import MAX_DRAG
    from spacesim.core.tle import tle_drag

    assert tle_drag(_with_bstar(" 99999 9")) == MAX_DRAG


@pytest.mark.parametrize("bstar", [0.0, -1e-4, float("nan"), float("inf"), float("-inf")])
def test_tle_drag_default_for_unusable_bstar(bstar, monkeypatch):
    from types import SimpleNamespace

    from spacesim.core import tle
    from spacesim.core.perturbations import DEFAULT_DRAG

    monkeypatch.setattr(tle, "_satrec", lambda rec: SimpleNamespace(bstar=bstar))
    assert tle.tle_drag(_iss()) == DEFAULT_DRAG
