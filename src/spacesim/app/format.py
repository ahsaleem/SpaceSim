"""Human-readable numbers for the panels."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

from spacesim.core.units import AU, DAY, M_EARTH, M_MOON, M_SUN, YEAR

_YEARS_AFTER_DAYS = 1000
_KM_DECIMALS_BELOW = 100.0  # km


def format_duration(seconds: float) -> str:
    """``"3 d 04:12:05"``, ``"04:12:05"`` under a day, ``"12.5 yr"`` past 1000 days."""
    if not math.isfinite(seconds):
        return "inf"
    sign = "-" if seconds < 0 else ""
    seconds = abs(seconds)
    if seconds >= _YEARS_AFTER_DAYS * DAY:
        return f"{sign}{seconds / YEAR:.1f} yr"
    total = int(seconds)
    days, rest = divmod(total, int(DAY))
    hours, rest = divmod(rest, 3600)
    minutes, secs = divmod(rest, 60)
    clock = f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{sign}{days} d {clock}" if days else f"{sign}{clock}"


def format_countdown(seconds: float) -> str:
    """``"T-00:12:00"`` before a time, ``"T+00:00:05"`` after it."""
    if seconds >= 0:
        return "T-" + format_duration(seconds)
    return "T+" + format_duration(-seconds)


def format_distance(m: float) -> str:
    """``"950 m"``, ``"384,400 km"``, or ``"5.20 AU"`` from 0.1 AU up."""
    if not math.isfinite(m):
        return "inf"
    size = abs(m)
    if size >= 0.1 * AU:
        return f"{m / AU:.2f} AU"
    if size >= 1000.0:
        km = m / 1000.0
        return f"{km:,.1f} km" if size < _KM_DECIMALS_BELOW * 1000.0 else f"{km:,.0f} km"
    return f"{m:.0f} m"


def format_mass(kg: float) -> str:
    """``"1.00 Msun"``, ``"5.97 Mearth"``, ``"1.00 Mmoon"`` from 0.1 of each, else kilograms."""
    if kg <= 0:
        return "0 kg"
    for unit, name in ((M_SUN, "Msun"), (M_EARTH, "Mearth"), (M_MOON, "Mmoon")):
        if kg >= 0.1 * unit:
            return f"{kg / unit:.2f} {name}"
    return f"{kg:.2e} kg"


def format_speed(ms: float) -> str:
    """``"7.66 km/s"``, or ``"12.0 m/s"`` under 1 km/s."""
    if not math.isfinite(ms):
        return "inf"
    return f"{ms / 1000.0:.2f} km/s" if abs(ms) >= 1000.0 else f"{ms:.1f} m/s"


_WARP_UNITS = ((DAY, "d"), (3600.0, "h"), (60.0, "min"), (1.0, "s"))


def warp_label(warp: float) -> str:
    """Sim time per real second in the largest whole unit: ``"1 s = 1.7 min"``."""
    for size, name in _WARP_UNITS:
        if warp >= size or size == 1.0:
            value = warp / size
            text = f"{value:.0f}" if value >= 100 else f"{value:.1f}".removesuffix(".0")
            return f"1 s = {text} {name}"
    raise AssertionError("unreachable")


def sim_clock(epoch: datetime | None, t: float) -> str:
    """``"2000-01-01 12:00:00 UTC"`` when the scenario has an epoch, else ``"T+ 3 d 04:12:05"``."""
    if epoch is not None:
        try:
            return (epoch + timedelta(seconds=t)).astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
        except (OverflowError, ValueError):
            pass  # beyond the calendar: fall back to elapsed time
    return "T+ " + format_duration(t)
