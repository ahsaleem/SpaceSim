"""Rocket-equation helpers, manoeuvre nodes and the burn frame. Imports no other core module."""

import math
from dataclasses import dataclass

import numpy as np

G0 = 9.80665  # m/s^2, standard gravity
MAX_DV_COMPONENT = 1e7  # m/s; larger components are rejected as garbage


@dataclass
class Engine:
    isp: float  # s
    propellant: float  # kg

    def __post_init__(self) -> None:
        if not (math.isfinite(self.isp) and self.isp > 0):
            raise ValueError(f"engine: isp must be finite and > 0, got {self.isp}")
        if not (math.isfinite(self.propellant) and self.propellant >= 0):
            raise ValueError(f"engine: propellant must be finite and >= 0, got {self.propellant}")


def check_dv_components(*components: float) -> None:
    if any(abs(c) > MAX_DV_COMPONENT for c in components):
        raise ValueError("Delta-v components must be at most 10,000 km/s")


@dataclass(frozen=True)
class Maneuver:
    time: float  # s
    prograde: float = 0.0  # m/s
    normal: float = 0.0  # m/s
    radial: float = 0.0  # m/s

    def __post_init__(self) -> None:
        for name in ("time", "prograde", "normal", "radial"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"maneuver: {name} must be finite, got {getattr(self, name)}")
        check_dv_components(self.prograde, self.normal, self.radial)

    @property
    def dv(self) -> float:
        return math.hypot(self.prograde, self.normal, self.radial)


def delta_v_remaining(mass: float, engine: Engine | None) -> float:
    if engine is None or engine.propellant <= 0:
        return 0.0
    return engine.isp * G0 * math.log(mass / (mass - engine.propellant))


def mass_after(mass: float, isp: float, dv: float) -> float:
    return mass * math.exp(-dv / (isp * G0))


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _perpendicular(a: np.ndarray) -> np.ndarray:
    """A unit vector perpendicular to the nonzero vector a, preferring a x z-hat."""
    for axis in (np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])):
        h = np.cross(a, axis)
        if np.linalg.norm(h) > 1e-9 * np.linalg.norm(a):
            return _unit(h)
    raise AssertionError("unreachable: a is parallel to both z-hat and x-hat")


def burn_frame(r_rel: np.ndarray, v_rel: np.ndarray) -> tuple[np.ndarray, bool]:
    """Rows are (prograde, normal, radial) unit vectors; flag is True on a fallback.

    Always returns a finite, orthonormal, right-handed frame. With r ~ 0 and v ~ 0
    the frame is the identity axes.
    """
    r = np.asarray(r_rel, dtype=float)
    v = np.asarray(v_rel, dtype=float)
    rn = np.linalg.norm(r)
    vn = np.linalg.norm(v)
    r_ok = rn > 0.0
    if vn >= 1e-6:
        prograde = v / vn
        h = np.cross(r, v)
        if r_ok and np.linalg.norm(h) >= 1e-9 * rn * vn:
            return np.vstack([prograde, _unit(h), np.cross(prograde, _unit(h))]), False
        normal = _perpendicular(prograde)
    elif r_ok:
        prograde = r / rn
        normal = _perpendicular(prograde)
    else:
        return np.eye(3), True
    return np.vstack([prograde, normal, np.cross(prograde, normal)]), True
