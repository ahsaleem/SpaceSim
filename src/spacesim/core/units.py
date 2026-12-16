"""Physical constants (SI) and unit-string parsing for scenario files and the UI."""

import math

G = 6.67430e-11
C = 299_792_458.0

AU = 1.495978707e11
KM = 1e3

MINUTE = 60.0
HOUR = 3600.0
DAY = 86400.0
YEAR = 365.25 * DAY

DEG = math.pi / 180

M_SUN = 1.98847e30
M_EARTH = 5.9722e24
M_MOON = 7.342e22
R_EARTH = 6.3781e6

# unit -> (dimension, factor to SI / radians)
_UNITS: dict[str, tuple[str, float]] = {
    "m": ("length", 1.0),
    "km": ("length", KM),
    "AU": ("length", AU),
    "au": ("length", AU),
    "kg": ("mass", 1.0),
    "Msun": ("mass", M_SUN),
    "Mearth": ("mass", M_EARTH),
    "s": ("time", 1.0),
    "min": ("time", MINUTE),
    "h": ("time", HOUR),
    "d": ("time", DAY),
    "day": ("time", DAY),
    "days": ("time", DAY),
    "yr": ("time", YEAR),
    "year": ("time", YEAR),
    "years": ("time", YEAR),
    "m/s": ("velocity", 1.0),
    "km/s": ("velocity", KM),
    "deg": ("angle", DEG),
    "rad": ("angle", 1.0),
}


def _lookup(unit: str) -> tuple[str, float]:
    try:
        return _UNITS[unit]
    except KeyError:
        raise ValueError(f"unknown unit '{unit}'") from None


def parse_quantity(value: float | str, default_unit: str) -> float:
    """Convert a number (read in ``default_unit``) or a "<number> <unit>" string to SI.

    Raises ValueError for unparsable input and for NaN or infinite results.
    """
    result = _parse_quantity(value, default_unit)
    if not math.isfinite(result):
        raise ValueError(f"{value!r} must be a finite number")
    return result


def _parse_quantity(value: float | str, default_unit: str) -> float:
    dimension, default_factor = _lookup(default_unit)
    if isinstance(value, (int, float)):
        return float(value) * default_factor
    parts = str(value).split()
    if not parts or len(parts) > 2:
        raise ValueError(f"cannot parse quantity {value!r}")
    try:
        number = float(parts[0])
    except ValueError:
        raise ValueError(f"cannot parse quantity {value!r}") from None
    if len(parts) == 1:
        return number * default_factor
    unit_dimension, factor = _lookup(parts[1])
    if unit_dimension != dimension:
        raise ValueError(f"expected {dimension}, got {unit_dimension} in {value!r}")
    return number * factor
