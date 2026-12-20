"""Persisted view settings (RenderOptions) in a small TOML file next to the window layout."""

from __future__ import annotations

import math
import tomllib
from dataclasses import fields
from pathlib import Path

import tomli_w

from spacesim.render.lighting import LightMode
from spacesim.render.renderer import RenderOptions

SETTINGS_FILE = "spacesim_settings.toml"

INTENSITY_RANGE = (0.3, 5.0)
AMBIENT_RANGE = (0.0, 0.5)
MIN_PX_RANGE = (0.0, 32.0)
TRAIL_LENGTH_RANGE = (10, 5000)


def parse_intensity_percent(text: str) -> float:
    """Light intensity fraction from typed text like "150" or "150 %", clamped to 30-500 %.

    Raises ValueError with a readable message for anything that is not a finite number.
    """
    cleaned = text.strip().removesuffix("%").strip()
    try:
        pct = float(cleaned)
    except ValueError:
        raise ValueError(f"'{text.strip()}' is not a percentage") from None
    if not math.isfinite(pct):
        raise ValueError(f"'{text.strip()}' is not a percentage")
    lo, hi = INTENSITY_RANGE
    return min(max(pct / 100.0, lo), hi)


def _num(v) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return None
    return float(v)


def _ranged(lo: float, hi: float):
    def parse(v):
        x = _num(v)
        return x if x is not None and lo <= x <= hi else None

    return parse


def _bool(v):
    return v if isinstance(v, bool) else None


def _color(v):
    if isinstance(v, list) and len(v) == 3:
        c = [_num(x) for x in v]
        if all(x is not None and 0.0 <= x <= 1.0 for x in c):
            return tuple(c)
    return None


def _direction(v):
    if isinstance(v, list) and len(v) == 3:
        d = [_num(x) for x in v]
        if all(x is not None for x in d) and any(d):
            return tuple(d)
    return None


def _mode(v):
    try:
        return LightMode(v)
    except ValueError:
        return None


def _trail_length(v):
    if isinstance(v, bool) or not isinstance(v, int):
        return None
    return v if TRAIL_LENGTH_RANGE[0] <= v <= TRAIL_LENGTH_RANGE[1] else None


_PARSERS = {
    "show_orbits": _bool,
    "show_trails": _bool,
    "min_px": _ranged(*MIN_PX_RANGE),
    "exaggerate": _bool,
    "light_intensity": _ranged(*INTENSITY_RANGE),
    "light_color": _color,
    "ambient": _ranged(*AMBIENT_RANGE),
    "light_mode": _mode,
    "fixed_direction": _direction,
    "show_labels": _bool,
    "trail_length": _trail_length,
    "show_belts": _bool,
    "show_rings": _bool,
    "show_tails": _bool,
}


def load_options(path: Path) -> RenderOptions:
    """Options from `path`; anything missing, unreadable or invalid keeps its default."""
    options = RenderOptions()
    try:
        data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):  # includes TOMLDecodeError and UnicodeDecodeError
        return options
    for name, parse in _PARSERS.items():
        if name in data:
            value = parse(data[name])
            if value is not None:
                setattr(options, name, value)
    return options


def save_options(options: RenderOptions, path: Path) -> None:
    """Write `options` to `path`; a failure to write is ignored (settings are a convenience)."""
    doc = {}
    for f in fields(options):
        v = getattr(options, f.name)
        doc[f.name] = str(v) if isinstance(v, LightMode) else list(v) if isinstance(v, tuple) else v
    try:
        Path(path).write_text(tomli_w.dumps(doc), encoding="utf-8")
    except OSError:
        pass
