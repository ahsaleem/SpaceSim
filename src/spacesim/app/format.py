"""Human-readable numbers for the panels."""

from __future__ import annotations

import math

from spacesim.core.units import AU, DAY, YEAR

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
