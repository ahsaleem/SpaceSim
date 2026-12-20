"""Kinematic asteroid belts: each rock is a Kepler orbit about its parent (or parent pair).

Rocks are not N-body particles. Their positions are computed with vectorised NumPy at the
current world time, so a belt costs one array pass per frame and nothing per physics step.
Looking right matters more than being exact: no drag, no J2, no rock-rock interaction.
"""

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from spacesim.core.world import World

MAX_BELT_COUNT = 20_000
MAX_TOTAL_ROCKS = 50_000
MAX_BELT_E = 0.3
MAX_BELT_SPREAD = math.pi / 2
MAX_BELT_TILT = math.pi
MU_RESYNC_TOL = 1e-9
_KEPLER_ITERATIONS = 6
_TWO_PI = 2.0 * math.pi


@dataclass
class Belt:
    name: str
    parent: int | tuple[int, int]
    inner: float  # m
    outer: float  # m
    count: int
    max_e: float = 0.1
    tilt: float = 0.0  # rad, tilt of the belt's mean plane about the scenario x axis
    spread: float = 0.05  # rad, 1-sigma inclination scatter
    color: tuple[float, float, float] = (0.6, 0.55, 0.5)
    seed: int = 0
    id: int = -1  # assigned by World.add_belt
    mu: float = 0.0  # parent mu the orbits are currently epoched to; kept by World/sync_belt_mu
    _epoch_time: float = field(default=0.0, init=False, repr=False, compare=False)
    _m_epoch: np.ndarray | None = field(default=None, init=False, repr=False, compare=False)
    _cache: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    # (key, positions) of the last belt_positions call; per belt, never shared by clone()
    _positions: tuple | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        def bad(field_name: str, why: str) -> ValueError:
            return ValueError(f"belt '{self.name}': {field_name} {why}")

        for fname in ("inner", "outer", "max_e", "tilt", "spread"):
            if not math.isfinite(getattr(self, fname)):
                raise bad(fname, f"must be finite, got {getattr(self, fname)}")
        if not 0 < self.inner < self.outer:
            raise bad("inner", f"must satisfy 0 < inner < outer, got {self.inner}, {self.outer}")
        if not 1 <= self.count <= MAX_BELT_COUNT:
            raise bad("count", f"must be 1 to {MAX_BELT_COUNT}, got {self.count}")
        if not 0 <= self.max_e <= MAX_BELT_E:
            raise bad("max_e", f"must be in [0, {MAX_BELT_E}], got {self.max_e}")
        if not 0 <= self.spread <= MAX_BELT_SPREAD:
            raise bad("spread", f"must be in [0, 90 deg], got {math.degrees(self.spread)} deg")
        if not 0 <= self.tilt <= MAX_BELT_TILT:
            raise bad("tilt", f"must be in [0, 180 deg], got {math.degrees(self.tilt)} deg")
        if isinstance(self.parent, tuple):
            if len(self.parent) != 2 or self.parent[0] == self.parent[1]:
                raise bad("parent", f"pair must be two different body ids, got {self.parent}")
            self.parent = (int(self.parent[0]), int(self.parent[1]))
        if not all(math.isfinite(c) and 0 <= c <= 1 for c in self.color) or len(self.color) != 3:
            raise bad("color", f"must be three values in [0, 1], got {self.color}")

    @property
    def parent_ids(self) -> tuple[int, ...]:
        return self.parent if isinstance(self.parent, tuple) else (self.parent,)

    def clone(self) -> "Belt":
        """Independent copy that keeps the epoch state (so rock positions are unchanged)."""
        out = Belt(
            self.name, self.parent, self.inner, self.outer, self.count, self.max_e, self.tilt,
            self.spread, self.color, self.seed, self.id, self.mu,
        )
        out._epoch_time = self._epoch_time
        out._m_epoch = self._m_epoch
        out._cache = self._cache  # derived purely from the fields above; arrays are never mutated
        return out


def belt_elements(belt: Belt) -> dict[str, np.ndarray]:
    """Per-rock a, e, i, raan, argp, M0, deterministic from belt.seed and cached."""
    cached = belt._cache.get("elements")
    if cached is not None:
        return cached
    rng = np.random.default_rng(belt.seed)
    n = belt.count
    a = np.sqrt(rng.uniform(belt.inner**2, belt.outer**2, n))  # uniform in area
    e = rng.uniform(0.0, belt.max_e, n)
    i = np.clip(np.abs(rng.normal(0.0, belt.spread, n)), 0.0, math.pi)  # to the mean plane
    raan = rng.uniform(0.0, _TWO_PI, n)
    argp = rng.uniform(0.0, _TWO_PI, n)
    m0 = rng.uniform(0.0, _TWO_PI, n)
    elements = {"a": a, "e": e, "i": i, "raan": raan, "argp": argp, "M0": m0}
    belt._cache["elements"] = elements
    return elements


def _basis(belt: Belt) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cached (P, Q, a^-1.5): perifocal x/y axes in the world frame, and the mean-motion factor.

    Same rotation as kepler.elements_to_state, Rz(raan) Rx(i) Rz(argp), in the belt's mean plane,
    then Rx(tilt) into the scenario frame.
    """
    cached = belt._cache.get("basis")
    if cached is not None:
        return cached
    el = belt_elements(belt)
    co, so = np.cos(el["raan"]), np.sin(el["raan"])
    ci, si = np.cos(el["i"]), np.sin(el["i"])
    cw, sw = np.cos(el["argp"]), np.sin(el["argp"])
    p = np.stack([co * cw - so * sw * ci, so * cw + co * sw * ci, sw * si], axis=1)
    q = np.stack([-co * sw - so * cw * ci, -so * sw + co * cw * ci, cw * si], axis=1)
    if belt.tilt:  # tilt the whole mean plane about x; folded in here so frames pay nothing
        ct, st = math.cos(belt.tilt), math.sin(belt.tilt)
        rx = np.array([[1.0, 0.0, 0.0], [0.0, ct, -st], [0.0, st, ct]])
        p, q = p @ rx.T, q @ rx.T
    out = (p, q, el["a"] ** -1.5)
    belt._cache["basis"] = out
    return out


def _semi_minor(belt: Belt) -> np.ndarray:
    cached = belt._cache.get("b")
    if cached is None:
        el = belt_elements(belt)
        cached = belt._cache["b"] = el["a"] * np.sqrt(1.0 - el["e"] ** 2)
    return cached


def _e32(belt: Belt) -> np.ndarray:
    cached = belt._cache.get("e32")
    if cached is None:
        cached = belt._cache["e32"] = belt_elements(belt)["e"].astype(np.float32)
    return cached


def parent_state(world: "World", belt: Belt) -> tuple[np.ndarray, float]:
    """Current position and mu of the belt's parent (the barycentre and summed mu for a pair)."""
    ids = belt.parent_ids
    rows = [world.index_of(i) for i in ids]
    mus = world.mu[rows]
    mu = float(mus.sum())
    if len(rows) == 1:
        return world.pos[rows[0]].copy(), mu
    return (world.pos[rows] * mus[:, None]).sum(axis=0) / mu, mu


def _mean_anomaly(belt: Belt, time: float) -> np.ndarray:
    _, _, a_inv = _basis(belt)
    m_epoch = belt_elements(belt)["M0"] if belt._m_epoch is None else belt._m_epoch
    n = math.sqrt(belt.mu) * a_inv
    return (m_epoch + n * (time - belt._epoch_time)) % _TWO_PI


def belt_positions(world: "World", belt: Belt) -> np.ndarray:
    """(count, 3) world positions of the rocks at world.time (read-only; reused while unchanged).

    The last result is kept on the belt and returned again while world time, the parent's centre
    and the belt's epoch are the same, so a paused view costs nothing. The mean anomaly is formed
    in float64; the Newton solve runs in float32 (a few km at AU scale, far below a pixel).
    """
    centre, _ = parent_state(world, belt)
    key = (world.time, centre.tobytes(), belt.mu, belt._epoch_time)
    last = belt._positions
    if last is not None and last[0] == key:
        return last[1]
    el = belt_elements(belt)
    p, q, _ = _basis(belt)
    a, b = el["a"], _semi_minor(belt)
    e = _e32(belt)
    m = _mean_anomaly(belt, world.time).astype(np.float32)
    ecc = e * np.sin(m)
    ecc += m
    sin_e = np.empty_like(m)
    cos_e = np.empty_like(m)
    work = np.empty_like(m)
    deriv = np.empty_like(m)
    for _ in range(_KEPLER_ITERATIONS):
        np.sin(ecc, out=sin_e)
        np.cos(ecc, out=cos_e)
        np.multiply(e, sin_e, out=work)
        np.subtract(ecc, work, out=work)
        work -= m  # f(E) = E - e sin E - M
        np.multiply(e, cos_e, out=deriv)
        np.subtract(np.float32(1.0), deriv, out=deriv)  # f'(E) = 1 - e cos E
        work /= deriv  # the Newton step dE
        ecc -= work
    # sin/cos of the last iterate, advanced by its final step d = work (tiny by now, so the
    # second-order error is nil); this saves a second sin/cos pass over every rock
    np.multiply(cos_e, work, out=deriv)
    np.multiply(sin_e, work, out=work)
    sin_e -= deriv  # sin(E - d) = sin E - d cos E
    cos_e += work  # cos(E - d) = cos E + d sin E
    cos_e -= e
    x = cos_e.astype(np.float64)
    x *= a  # x = a (cos E - e)
    y = sin_e.astype(np.float64)
    y *= b  # y = b sin E
    out = x[:, None] * p
    out += y[:, None] * q
    out += centre
    out.flags.writeable = False
    belt._positions = (key, out)
    return out


def reepoch(belt: Belt, time: float, new_mu: float) -> None:
    """Switch the belt to new_mu at `time` without moving any rock at that instant."""
    belt._m_epoch = _mean_anomaly(belt, time)
    belt._epoch_time = time
    belt.mu = new_mu


def sync_belt_mu(world: "World") -> None:
    """Re-epoch every belt whose parent mu changed by more than MU_RESYNC_TOL (relative)."""
    for belt in world.belts:
        _, mu = parent_state(world, belt)
        if abs(mu - belt.mu) > MU_RESYNC_TOL * belt.mu:
            reepoch(belt, world.time, mu)


def reparent_belts(world: "World", absorbed_id: int, absorber_id: int) -> None:
    """Point belts parented to `absorbed_id` at `absorber_id` (a pair that collapses becomes single)."""
    for belt in world.belts:
        if absorbed_id not in belt.parent_ids:
            continue
        ids = tuple(absorber_id if i == absorbed_id else i for i in belt.parent_ids)
        belt.parent = ids[0] if len(set(ids)) == 1 else ids
