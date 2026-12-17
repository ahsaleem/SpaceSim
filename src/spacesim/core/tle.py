"""TLE parsing and SGP4 states. Pure core: no render, app or imgui."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import numpy as np
from sgp4.api import Satrec, jday

from spacesim.core.bodies import MAX_DRAG
from spacesim.core.perturbations import DEFAULT_DRAG
from spacesim.core.units import DEG

OBLIQUITY_J2000 = 23.439 * DEG

SGP4_ERRORS = {
    1: "mean eccentricity out of range",
    2: "mean motion is negative",
    3: "perturbed eccentricity out of range",
    4: "semilatus rectum is negative",
    5: "satellite is underground",
    6: "satellite has decayed",
}

_MIN_LEN = 69
_DIGITS = "0123456789"


class TleError(ValueError):
    """A TLE could not be parsed or propagated."""


@dataclass(frozen=True)
class TleRecord:
    name: str
    line1: str
    line2: str

    @property
    def norad_id(self) -> int:
        return int(self.line1[2:7])


def _checksum(line: str) -> int:
    total = 0
    for c in line[:68]:
        if c in _DIGITS:
            total += int(c)
        elif c == "-":
            total += 1
    return total % 10


def _is_ascii_int(field: str) -> bool:
    field = field.strip()
    return bool(field) and all(c in _DIGITS for c in field)


def _check_set(line1: str, line2: str) -> str | None:
    """Return a problem description, or None if the set is valid."""
    for label, ln in (("1", line1), ("2", line2)):
        if len(ln) < _MIN_LEN:
            return f"line {label} is too short ({len(ln)} characters, need {_MIN_LEN})"
        if ln[68] not in _DIGITS or int(ln[68]) != _checksum(ln):
            return f"line {label} checksum mismatch"
    if not (_is_ascii_int(line1[2:7]) and _is_ascii_int(line2[2:7])):
        return "catalogue number is not numeric"
    if line1[2:7] != line2[2:7]:
        return "catalogue numbers of line 1 and line 2 differ"
    return None


def parse_tle_text(text: str) -> tuple[list[TleRecord], list[str]]:
    """Parse 2- or 3-line element sets. Returns (records, error strings).

    Never raises on bad input: each bad set adds one error "line N: ..." and parsing
    resumes at the next line starting with "1 ".
    """
    lines = [(n, ln.rstrip()) for n, ln in enumerate(text.splitlines(), 1)]
    lines = [(n, ln) for n, ln in lines if ln.strip()]
    records: list[TleRecord] = []
    errors: list[str] = []
    k = 0
    while k < len(lines):
        n, ln = lines[k]
        name: str | None = None
        if not ln.startswith("1 "):
            if k + 1 < len(lines) and lines[k + 1][1].startswith("1 ") and not ln.startswith("2 "):
                name = ln.strip()
                k += 1
                n, ln = lines[k]
            else:
                errors.append(f"line {n}: unexpected text, expected a name or a line starting '1 '")
                k += 1
                continue
        line1 = ln
        if k + 1 >= len(lines) or not lines[k + 1][1].startswith("2 "):
            errors.append(f"line {n}: line 1 is not followed by a line starting '2 '")
            k += 1
            continue
        line2 = lines[k + 1][1]
        try:
            problem = _check_set(line1, line2)
            if problem is None:
                rec = TleRecord(name or f"NORAD {int(line1[2:7])}", line1, line2)
        except Exception as exc:  # noqa: BLE001 - one bad set must not abort the parse
            problem = f"invalid element set ({exc})"
        k += 2
        if problem:
            errors.append(f"line {n}: {problem}")
            continue
        records.append(rec)
    return records, errors


def _satrec(rec: TleRecord) -> Satrec:
    try:
        return Satrec.twoline2rv(rec.line1, rec.line2)
    except Exception as exc:  # sgp4 raises assorted errors on malformed fields
        raise TleError(f"{rec.name}: {exc}") from exc


def _utc(when: datetime) -> datetime:
    if when.tzinfo is None:
        return when.replace(tzinfo=UTC)
    return when.astimezone(UTC)


def tle_epoch(rec: TleRecord) -> datetime:
    """The element set epoch as an aware UTC datetime."""
    sat = _satrec(rec)
    jd = sat.jdsatepoch
    fr = sat.jdsatepochF
    days = (jd - 2440587.5) + fr  # days since the Unix epoch
    secs = round(days * 86400.0, 6)
    return datetime(1970, 1, 1, tzinfo=UTC) + timedelta(seconds=secs)


def tle_state(rec: TleRecord, when: datetime) -> tuple[np.ndarray, np.ndarray]:
    """TEME position (m) and velocity (m/s) at `when`.

    A naive `when` is treated as UTC. Raises TleError if SGP4 reports an error.
    """
    t = _utc(when)
    jd, fr = jday(t.year, t.month, t.day, t.hour, t.minute, t.second + t.microsecond / 1e6)
    code, r, v = _satrec(rec).sgp4(jd, fr)
    if code != 0:
        raise TleError(f"{rec.name}: {SGP4_ERRORS.get(code, f'SGP4 error {code}')}")
    pos = np.array(r, dtype=float) * 1000.0
    vel = np.array(v, dtype=float) * 1000.0
    if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(vel))):
        raise TleError(f"{rec.name}: propagation gave a non-finite state")
    return pos, vel


def tle_drag(rec: TleRecord) -> float:
    """Ballistic coefficient Cd*A/m (m^2/kg) from B*, capped at MAX_DRAG.

    DEFAULT_DRAG if B* is not positive and finite.
    """
    bstar = _satrec(rec).bstar
    if math.isfinite(bstar) and bstar > 0:
        return min(2.0 * bstar / 0.15696615, MAX_DRAG)
    return DEFAULT_DRAG


def equatorial_to_ecliptic(v: np.ndarray) -> np.ndarray:
    """Rotate an equatorial vector into the ecliptic frame (rotation about x)."""
    c, s = math.cos(OBLIQUITY_J2000), math.sin(OBLIQUITY_J2000)
    x, y, z = np.asarray(v, dtype=float)
    return np.array([x, c * y + s * z, -s * y + c * z])
