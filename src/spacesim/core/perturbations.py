"""J2 oblateness and atmospheric drag accelerations (pure NumPy, vectorised)."""

import math

import numpy as np

from spacesim.core.units import G
from spacesim.core.world import World

DRAG_CEILING = 2.0e6  # m of altitude; no drag at or above this
DEFAULT_DRAG = 0.01  # m^2/kg (Cd*A/m)
BURNUP_ALTITUDE = 80e3  # m; with perturbations on, a test particle this low burns up
J2_RANGE = 50.0  # body radii; beyond this J2 is below ~4e-7 of gravity and is skipped
SMALL_WORLD = 32  # bodies; J2 for worlds this small runs on plain floats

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
# ln(rho) = _LN_A[row] + h * _LN_B[row]: one exp per body for the drag loop
_LN_A = np.log(_RHO0) + _BASE / _SCALE
_LN_B = -1.0 / _SCALE


def density(alt: np.ndarray) -> np.ndarray:
    """Air density in kg/m^3 at altitude `alt` (m). Sea-level below 0, last row above 1000 km, 0 from the ceiling."""
    alt = np.asarray(alt, dtype=np.float64)
    h = np.maximum(alt, 0.0)
    row = np.clip(np.searchsorted(_BASE, h, side="right") - 1, 0, len(_BASE) - 1)
    rho = _RHO0[row] * np.exp(-(h - _BASE[row]) / _SCALE[row])
    return np.where(alt >= DRAG_CEILING, 0.0, rho)


def _density_below_ceiling(alt: np.ndarray) -> np.ndarray:
    """density() for altitudes known to be under DRAG_CEILING, with fewer array passes."""
    h = np.maximum(alt, 0.0)
    row = _BASE.searchsorted(h, side="right") - 1
    return np.exp(_LN_A[row] + h * _LN_B[row])


def _j2_sources(world: World) -> list[tuple[int, float, float, tuple, float, float]]:
    """(row, min r^2, max r^2, pole, -1.5*J2*mu*R^2, mu) per oblate body; kept until invalidate()."""

    def build():
        j2, mu, radius, pole = world.j2, world.mu, world.radius, world.pole
        return [
            (int(k), float(0.5 * radius[k]) ** 2, float(J2_RANGE * radius[k]) ** 2,
             tuple(pole[k].tolist()), float(-1.5 * j2[k] * mu[k] * radius[k] ** 2), float(mu[k]))
            for k in np.flatnonzero((j2 > 0) & (radius > 0) & (mu > 0))
        ]

    return world.cached("j2_sources", build)


def _drag_plan(world: World) -> tuple[list[tuple[int, float, np.ndarray]], np.ndarray] | None:
    """([(row, (R + ceiling)^2, air spin matrix)] per atmosphere body, dragged test-particle rows).

    None when nothing can feel drag. The spin matrix W gives the air velocity r @ W = omega x r.
    """

    def build():
        atm = np.flatnonzero(world.atmosphere & (world.radius > 0))
        cand = np.flatnonzero(world.test_particle & (world.drag > 0))
        if atm.size == 0 or cand.size == 0:
            return None
        bodies = []
        for k in atm:
            wx, wy, wz = world.spin[k] * world.pole[k]
            spin = np.array([[0.0, wz, -wy], [-wz, 0.0, wx], [wy, -wx, 0.0]])
            bodies.append((int(k), (world.radius[k] + DRAG_CEILING) ** 2, spin))
        return bodies, cand

    return world.cached("drag_plan", build)


def j2_accelerations(world: World, pos: np.ndarray) -> np.ndarray:
    """J2 acceleration on every body from 0.5 to J2_RANGE radii of an oblate body (N, 3).

    Small worlds use plain floats (NumPy's per-call overhead dominates there). Both paths do
    the same IEEE operations in the same order, so a body's result does not depend on N:
    a prediction (which drops test particles) still matches the live run bit for bit.
    """
    sources = _j2_sources(world)
    if len(world) <= SMALL_WORLD:
        return _j2_small(world, pos, sources)
    out = None
    massive, mu = world.massive, world.mu
    for k, lo, hi, axis, c, mu_k in sources:
        r = pos - pos[k]
        rx, ry, rz = r[:, 0], r[:, 1], r[:, 2]
        r2 = rx * rx + ry * ry + rz * rz
        ok = (r2 >= lo) & (r2 <= hi)  # lo > 0 also leaves out the oblate body itself
        if not ok.any():
            continue
        ax, ay, az = axis
        inv = ok / np.maximum(r2, lo)  # 1/|r|^2 in range, 0 outside
        z = rx * ax + ry * ay + rz * az
        coeff = c * inv * inv * np.sqrt(inv)  # c / |r|^5
        cz = coeff * z
        f = coeff - 5.0 * cz * z * inv
        g = 2.0 * cz
        a = f[:, None] * r + g[:, None] * np.array(axis)
        # Newton's third law: massive targets pull back on the oblate body.
        for i in (ok & massive).nonzero()[0].tolist():
            a[k] -= (mu[i] / mu_k) * a[i]
        out = a if out is None else out + a
    return np.zeros((len(world), 3)) if out is None else out


def _j2_small(world: World, pos: np.ndarray, sources) -> np.ndarray:
    """j2_accelerations for a few bodies, one float at a time."""
    rows = pos.tolist()
    out = [[0.0, 0.0, 0.0] for _ in rows]
    massive, mu = world.cached("j2_small_lists", lambda: (world.massive.tolist(), world.mu.tolist()))
    for k, lo, hi, axis, c, mu_k in sources:
        ax, ay, az = axis
        kx, ky, kz = rows[k]
        bx = by = bz = 0.0  # reaction on the oblate body, added once like the NumPy path
        for i, (x, y, w) in enumerate(rows):
            x, y, w = x - kx, y - ky, w - kz
            r2 = x * x + y * y + w * w
            if r2 < lo or r2 > hi:
                continue
            inv = 1.0 / r2
            z = x * ax + y * ay + w * az
            coeff = c * inv * inv * math.sqrt(inv)
            cz = coeff * z
            f = coeff - 5.0 * cz * z * inv
            g = 2.0 * cz
            a = (f * x + g * ax, f * y + g * ay, f * w + g * az)
            o = out[i]
            o[0] += a[0]
            o[1] += a[1]
            o[2] += a[2]
            if massive[i]:
                m = mu[i] / mu_k
                bx -= m * a[0]
                by -= m * a[1]
                bz -= m * a[2]
        rk = out[k]
        rk[0] += bx
        rk[1] += by
        rk[2] += bz
    return np.array(out, dtype=np.float64).reshape(len(rows), 3)


def j2_potential_energy(world: World) -> float:
    """J2 potential energy (J) of the massive bodies, with j2_accelerations' cut-offs."""
    massive, mu = world.massive, world.mu
    total = 0.0
    for k, lo, hi, axis, c, _ in _j2_sources(world):
        if not massive[k]:
            continue
        r = world.pos - world.pos[k]
        r2 = np.einsum("ij,ij->i", r, r)
        ok = massive & (r2 >= lo) & (r2 <= hi)
        ok[k] = False
        if not ok.any():
            continue
        r2 = r2[ok]
        z = r[ok] @ np.array(axis)
        # U = (mu/r) J2 (R/r)^2 (3 z^2/r^2 - 1)/2 per unit target mass; c = -1.5 J2 mu R^2
        u = -c / 3.0 / (r2 * np.sqrt(r2)) * (3.0 * z * z / r2 - 1.0)
        total += float(np.sum(mu[ok] / G * u))
    return total


def drag_accelerations(world: World, pos: np.ndarray, vel: np.ndarray) -> np.ndarray:
    """Drag acceleration (N, 3). Also stores it, with the drag timescale, in world.drag_cache."""
    acc = np.zeros((len(world), 3))
    plan = _drag_plan(world)
    if plan is None:  # no atmosphere or nothing dragged: no per-body work at all
        world.drag_cache = (acc, math.inf)
        return acc
    air_bodies, cand = plan
    cand_pos = pos[cand]
    offsets = []
    best = np.full(cand.size, np.inf)  # squared distance to the nearest atmosphere body
    owner = np.full(cand.size, -1)
    for n, (k, reach2, _) in enumerate(air_bodies):
        d = cand_pos - pos[k]
        d2 = np.einsum("ij,ij->i", d, d)
        sel = (d2 < reach2) & (d2 < best) & (cand != k)
        best[sel] = d2[sel]
        owner[sel] = n
        offsets.append(d)
    tau = math.inf
    radius, drag = world.radius, world.drag
    for n, (k, _, spin) in enumerate(air_bodies):
        mine = (owner == n).nonzero()[0]
        if mine.size == 0:
            continue
        if mine.size == cand.size:  # the usual case: every dragged body is near this one
            rows, r, d2 = cand, offsets[n], best
        else:
            rows, r, d2 = cand[mine], offsets[n][mine], best[mine]
        v_rel = vel[rows] - vel[k] - r @ spin
        s = np.sqrt(np.einsum("ij,ij->i", v_rel, v_rel))
        alt = np.sqrt(d2) - radius[k]
        k_drag = 0.5 * _density_below_ceiling(alt) * drag[rows]
        acc[rows] = (-k_drag * s)[:, None] * v_rel
        # |v_rel| / |a| = 1 / (k_drag * |v_rel|); rows below burn-up are about to be removed.
        rate = k_drag * s
        rate[alt < BURNUP_ALTITUDE] = 0.0
        top = float(rate.max())
        if top > 0:
            tau = min(tau, 1.0 / top)
    world.drag_cache = (acc, tau)
    return acc


def perturbation_accelerations(world: World, pos: np.ndarray, vel: np.ndarray) -> np.ndarray:
    drag = drag_accelerations(world, pos, vel)
    if not _j2_sources(world):
        return drag
    j2 = j2_accelerations(world, pos)
    if _drag_plan(world) is not None:
        j2 += drag
    return j2


def drag_timescale(world: World) -> float:
    """Shortest |v_rel| / |a_drag| over dragged bodies above BURNUP_ALTITUDE (s); inf if none.

    Read from the drag stored by the last force evaluation; computed only when there is none.
    """
    if world.drag_cache is None:
        drag_accelerations(world, world.pos, world.vel)
    return world.drag_cache[1]
