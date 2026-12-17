"""J2 oblateness and atmospheric drag accelerations (pure NumPy, vectorised)."""

import numpy as np

from spacesim.core.world import World

DRAG_CEILING = 2.0e6  # m of altitude; no drag at or above this
DEFAULT_DRAG = 0.01  # m^2/kg (Cd*A/m)

# Vallado Table 8-4: (base altitude km, rho0 kg/m^3, scale height km)
_ROWS_KM = (
    (0, 1.225, 7.249), (25, 3.899e-2, 6.349), (30, 1.774e-2, 6.682), (40, 3.972e-3, 7.554),
    (50, 1.057e-3, 8.382), (60, 3.206e-4, 7.714), (70, 8.770e-5, 6.549), (80, 1.905e-5, 5.799),
    (90, 3.396e-6, 5.382), (100, 5.297e-7, 5.877), (110, 9.661e-8, 7.263), (120, 2.438e-8, 9.473),
    (130, 8.484e-9, 12.636), (140, 3.845e-9, 16.149), (150, 2.070e-9, 22.523), (180, 5.464e-10, 29.740),
    (200, 2.789e-10, 37.105), (250, 7.248e-11, 45.546), (300, 2.418e-11, 53.628),
    (350, 9.518e-12, 53.298), (400, 3.725e-12, 58.515), (450, 1.585e-12, 60.828),
    (500, 6.967e-13, 63.822), (600, 1.454e-13, 71.835), (700, 3.614e-14, 88.667),
    (800, 1.170e-14, 124.64), (900, 5.245e-15, 181.05), (1000, 3.019e-15, 268.00),
)
DENSITY_TABLE: tuple[tuple[float, float, float], ...] = tuple(
    (h * 1e3, rho, H * 1e3) for h, rho, H in _ROWS_KM
)
_BASE = np.array([r[0] for r in DENSITY_TABLE])
_RHO0 = np.array([r[1] for r in DENSITY_TABLE])
_SCALE = np.array([r[2] for r in DENSITY_TABLE])


def density(alt: np.ndarray) -> np.ndarray:
    """Air density in kg/m^3 at altitude `alt` (m). Sea-level below 0, last row above 1000 km, 0 from the ceiling."""
    alt = np.asarray(alt, dtype=np.float64)
    h = np.maximum(alt, 0.0)
    row = np.clip(np.searchsorted(_BASE, h, side="right") - 1, 0, len(_BASE) - 1)
    rho = _RHO0[row] * np.exp(-(h - _BASE[row]) / _SCALE[row])
    return np.where(alt >= DRAG_CEILING, 0.0, rho)


def j2_accelerations(world: World, pos: np.ndarray) -> np.ndarray:
    out = np.zeros((len(world), 3))
    j2 = world.j2
    mu, radius, pole, massive = world.mu, world.radius, world.pole, world.massive
    for k in np.flatnonzero((j2 > 0) & (radius > 0) & (mu > 0)):
        r = pos - pos[k]
        r2 = np.einsum("ij,ij->i", r, r)
        ok = r2 >= (0.5 * radius[k]) ** 2
        ok[k] = False
        if not ok.any():
            continue
        r, r2 = r[ok], r2[ok]
        axis = pole[k]
        z = r @ axis
        coeff = -1.5 * j2[k] * mu[k] * radius[k] ** 2 / r2**2.5
        a = coeff[:, None] * ((1.0 - 5.0 * z * z / r2)[:, None] * r + 2.0 * z[:, None] * axis)
        idx = np.flatnonzero(ok)
        out[idx] += a
        # Newton's third law: massive targets pull back on the oblate body.
        heavy = massive[idx]
        if heavy.any():
            out[k] -= (mu[idx[heavy]] / mu[k]) @ a[heavy]
    return out


def _drag(world: World, pos: np.ndarray, vel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drag acceleration (N, 3) and the speed relative to the air (N,)."""
    n = len(world)
    acc = np.zeros((n, 3))
    speed = np.zeros(n)
    atm = np.flatnonzero(world.atmosphere & (world.radius > 0))
    if atm.size == 0:
        return acc, speed
    candidates = world.test_particle & (world.drag > 0)
    best = np.full(n, np.inf)
    owner = np.full(n, -1)
    for k in atm:
        d = np.linalg.norm(pos - pos[k], axis=1)
        sel = candidates & (d - world.radius[k] < DRAG_CEILING) & (d < best)
        sel[k] = False
        best[sel] = d[sel]
        owner[sel] = k
    for k in atm:
        rows = np.flatnonzero(owner == k)
        if rows.size == 0:
            continue
        r = pos[rows] - pos[k]
        v_rel = vel[rows] - vel[k] - world.spin[k] * np.cross(world.pole[k], r)
        s = np.linalg.norm(v_rel, axis=1)
        rho = density(best[rows] - world.radius[k])
        acc[rows] = (-0.5 * rho * world.drag[rows] * s)[:, None] * v_rel
        speed[rows] = s
    return acc, speed


def drag_accelerations(world: World, pos: np.ndarray, vel: np.ndarray) -> np.ndarray:
    return _drag(world, pos, vel)[0]


def perturbation_accelerations(world: World, pos: np.ndarray, vel: np.ndarray) -> np.ndarray:
    if not (world.j2.any() or world.atmosphere.any()):
        return np.zeros((len(world), 3))
    return j2_accelerations(world, pos) + drag_accelerations(world, pos, vel)


def drag_timescale(world: World) -> float:
    """Shortest |v_rel| / |a_drag| over dragged bodies (s); inf when nothing is dragged."""
    acc, speed = _drag(world, world.pos, world.vel)
    mag = np.linalg.norm(acc, axis=1)
    live = mag > 0
    if not live.any():
        return float("inf")
    return float(np.min(speed[live] / mag[live]))
