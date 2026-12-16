"""Two-body (Kepler) maths: orbital elements <-> state vectors, Kepler's equation, conics.

Elements are stored with the semi-latus rectum ``p`` rather than the semi-major axis so that
parabolic orbits (e = 1, a = infinity) are representable. Angles are radians in [0, 2*pi).
"""

import math
from dataclasses import dataclass

import numpy as np

TWO_PI = 2.0 * math.pi
_SINGULAR_TOL = 1e-10
_OPEN_TOL = 1e-12


def _wrap(angle: float) -> float:
    wrapped = angle % TWO_PI
    return 0.0 if wrapped >= TWO_PI else wrapped


@dataclass(frozen=True)
class OrbitalElements:
    p: float  # semi-latus rectum (m)
    e: float  # eccentricity
    i: float  # inclination
    raan: float  # right ascension / longitude of the ascending node
    argp: float  # argument of periapsis
    nu: float  # true anomaly

    @classmethod
    def from_a(
        cls,
        a: float,
        e: float,
        i: float = 0.0,
        raan: float = 0.0,
        argp: float = 0.0,
        nu: float = 0.0,
    ) -> "OrbitalElements":
        if not ((a > 0 and 0 <= e < 1) or (a < 0 and e > 1)):
            raise ValueError(
                f"inconsistent orbit: a={a}, e={e} (need a>0 with 0<=e<1, or a<0 with e>1)"
            )
        return cls(a * (1 - e * e), e, i, raan, argp, nu)

    @property
    def is_open(self) -> bool:
        return self.e >= 1 - _OPEN_TOL

    @property
    def a(self) -> float:
        if abs(1 - self.e) < _OPEN_TOL:
            return math.inf
        return self.p / (1 - self.e * self.e)

    @property
    def periapsis(self) -> float:
        return self.p / (1 + self.e)

    @property
    def apoapsis(self) -> float:
        return math.inf if self.is_open else self.p / (1 - self.e)

    def period(self, mu: float) -> float:
        return math.inf if self.is_open else TWO_PI * math.sqrt(self.a**3 / mu)


def solve_kepler(M: float, e: float, tol: float = 1e-12) -> float:
    """Eccentric anomaly E with E - e*sin(E) = M (elliptic orbits)."""
    M_wrapped = M % TWO_PI
    E = M_wrapped if e < 0.8 else math.pi
    for _ in range(50):
        dE = (E - e * math.sin(E) - M_wrapped) / (1 - e * math.cos(E))
        E -= dE
        if abs(dE) < tol:
            break
    return E + (M - M_wrapped)


def _require_elliptic(e: float) -> None:
    if e >= 1:
        raise ValueError(f"mean anomaly is only defined here for elliptic orbits, got e={e}")


def mean_to_true(M: float, e: float) -> float:
    _require_elliptic(e)
    E = solve_kepler(M, e)
    return _wrap(2 * math.atan2(math.sqrt(1 + e) * math.sin(E / 2),
                                math.sqrt(1 - e) * math.cos(E / 2)))


def true_to_mean(nu: float, e: float) -> float:
    _require_elliptic(e)
    E = 2 * math.atan2(math.sqrt(1 - e) * math.sin(nu / 2), math.sqrt(1 + e) * math.cos(nu / 2))
    return _wrap(E - e * math.sin(E))


def time_to_true_anomaly(el: OrbitalElements, mu: float, nu_target: float) -> float:
    """Smallest positive time from el.nu to nu_target on an elliptic orbit."""
    if el.is_open:
        raise ValueError("orbit is open")
    dM = _wrap(true_to_mean(_wrap(nu_target), el.e) - true_to_mean(el.nu, el.e))
    if dM < 1e-12:
        dM = TWO_PI
    return dM / (TWO_PI / el.period(mu))


def _perifocal_to_inertial(el: OrbitalElements) -> np.ndarray:
    """Rotation Rz(raan) @ Rx(i) @ Rz(argp)."""
    cO, sO = math.cos(el.raan), math.sin(el.raan)
    ci, si = math.cos(el.i), math.sin(el.i)
    cw, sw = math.cos(el.argp), math.sin(el.argp)
    return np.array([
        [cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci, sO * si],
        [sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci, -cO * si],
        [sw * si, cw * si, ci],
    ])


def elements_to_state(mu: float, el: OrbitalElements) -> tuple[np.ndarray, np.ndarray]:
    """Position and velocity relative to the focus."""
    c, s = math.cos(el.nu), math.sin(el.nu)
    r_pf = np.array([c, s, 0.0]) * (el.p / (1 + el.e * c))
    v_pf = np.array([-s, el.e + c, 0.0]) * math.sqrt(mu / el.p)
    R = _perifocal_to_inertial(el)
    return R @ r_pf, R @ v_pf


def _signed_angle(frm: np.ndarray, to: np.ndarray, axis: np.ndarray) -> float:
    return math.atan2(float(np.dot(np.cross(frm, to), axis)), float(np.dot(frm, to)))


def state_to_elements(mu: float, r, v) -> OrbitalElements:
    """Osculating elements. Undefined angles fall back to 0 (see module docstring)."""
    r = np.asarray(r, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    h = np.cross(r, v)
    h_norm = float(np.linalg.norm(h))
    if h_norm <= 1e-12 * float(np.linalg.norm(r)) * float(np.linalg.norm(v)) or h_norm == 0.0:
        # Purely radial motion (dropped from rest, or moving straight up/down): a degenerate
        # conic with no defined plane. Report it as an open, zero-width orbit with finite angles.
        return OrbitalElements(0.0, 1.0, 0.0, 0.0, 0.0, 0.0)
    h_hat = h / h_norm
    p = h_norm * h_norm / mu
    r_norm = float(np.linalg.norm(r))
    e_vec = ((np.dot(v, v) - mu / r_norm) * r - np.dot(r, v) * v) / mu
    e = float(np.linalg.norm(e_vec))
    i = math.atan2(math.hypot(h[0], h[1]), h[2])

    node = np.array([-h[1], h[0], 0.0])
    node_norm = float(np.linalg.norm(node))
    if node_norm > _SINGULAR_TOL * h_norm:
        n_hat = node / node_norm
        raan = _wrap(math.atan2(n_hat[1], n_hat[0]))
    else:  # equatorial: measure from +x
        n_hat = np.array([1.0, 0.0, 0.0])
        raan = 0.0

    if e > _SINGULAR_TOL:
        argp = _wrap(_signed_angle(n_hat, e_vec, h_hat))
        nu = _wrap(_signed_angle(e_vec, r, h_hat))
    else:  # circular: nu is the argument of latitude (or true longitude)
        argp = 0.0
        nu = _wrap(_signed_angle(n_hat, r, h_hat))
    return OrbitalElements(p, e, i, raan, argp, nu)


def conic_points(el: OrbitalElements, n: int = 256, max_radius: float | None = None) -> np.ndarray:
    """(n, 3) points along the orbit, relative to the focus. All zeros for radial motion.

    Closed orbits start at the current true anomaly, so the first vertex is the body itself.
    """
    if el.p <= 0.0:
        return np.zeros((n, 3))
    if el.is_open:
        R = max_radius or 20 * el.periapsis
        nu_asymptote = math.acos(max(-1.0, -1 / el.e)) - 1e-3
        nu_radius = math.acos(min(1.0, max(-1.0, (el.p / R - 1) / el.e)))
        nu_max = min(nu_asymptote, nu_radius)
        nu = np.linspace(-nu_max, nu_max, n)
    else:
        nu = el.nu + np.linspace(0.0, TWO_PI, n, endpoint=False)  # first vertex = the body
    r = el.p / (1 + el.e * np.cos(nu))
    pts_pf = np.stack([r * np.cos(nu), r * np.sin(nu), np.zeros_like(nu)], axis=1)
    return pts_pf @ _perifocal_to_inertial(el).T
