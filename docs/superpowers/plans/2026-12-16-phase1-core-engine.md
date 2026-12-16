# Phase 1: Core Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A headless, fully tested N-body engine (`spacesim.core`). It loads TOML scenarios with planets, moons, satellites of moons and black holes, advances them under real gravity with time warp, and reports orbits through a CLI.

**Architecture:** Pure NumPy, no GL and no UI. Body metadata lives in `Body` dataclasses. Positions and velocities live in float64 `(N,3)` arrays on a `World`, and each body has a stable integer id. A symplectic leapfrog integrator advances the state. Massive bodies pull on everything; satellites and asteroids are test particles. Keplerian elements are used only to place bodies and to describe their orbits.

**Tech Stack:** Python ≥ 3.11, NumPy, tomli-w (TOML writing; reading uses stdlib `tomllib`), pytest, ruff.

**Spec:** `docs/superpowers/specs/2026-12-16-spacesim-v2-design.md`

## Global Constraints

- Python `>=3.11`. Runtime dependencies in this phase: `numpy>=1.26`, `tomli-w>=1.0` only.
- Internal units are SI (m, kg, s) and angles are radians. Unit strings are parsed only in `scenario.py`, using `units.parse_quantity`.
- All state arrays are `np.float64`.
- Nothing in `spacesim.core` imports GL, imgui, Pillow or anything else under `spacesim.render` or `spacesim.app`.
- The UI and other modules refer to bodies by `Body.id` (a stable int). Array indices are internal to `World`.
- Package layout: `src/spacesim/...`, tests in `tests/`. Run everything from the repo root.
- Version string: `spacesim.__version__ == "0.3.0"`.
- Every commit passes `ruff check .` and `pytest`.

## Review Focus

1. **Circular or equatorial orbits** (e = 0 or i = 0, the default for most user-made satellites). `state_to_elements` must not return NaN; RAAN and argument of periapsis fall back to 0 (test in Task 4).
2. **Escape trajectories** (e ≥ 1, including e = 1 exactly). Elements, period and orbit-line sampling must stay finite or be `inf`. Never NaN, never an exception (tests in Task 4).
3. **A satellite falls into its planet.** It is removed with a `CollisionEvent`, the planet keeps its mass, and no NaN appears in the arrays (test in Task 7).
4. **Time warp pushed far too high.** The simulation must not freeze or make huge, inaccurate steps. It caps substeps, falls behind and sets `warp_limited` (test in Task 8).
5. **A parent is removed or absorbed while it still has children** (a satellite of a satellite). Children are re-parented to the grandparent and nothing crashes (test in Task 3).

---

### Task 1: Repository bootstrap

**Files:**
- Move: `src/` → `legacy/src/`, `main.py` → `legacy/main.py`, `requirements.txt` → `legacy/requirements.txt` (legacy keeps working via `cd legacy && python main.py`)
- Copy textures: `legacy/src/assets/earth_4k.jpg` → `assets/textures/earth_day.jpg`, `earth_4k_night.jpg` → `earth_night.jpg`, `moon_4k_jpg.jpeg` → `moon.jpg`, `sun_4k.jpg` → `sun.jpg`, `gold_texture.jpg` → `gold.jpg`, `solar_panel_2.jpg` → `solar_panel.jpg`
- Create: `pyproject.toml`, `src/spacesim/__init__.py`, `src/spacesim/core/__init__.py`, `tests/__init__.py`, `tests/core/__init__.py` (both empty, so tests can import shared helpers), `tests/test_package.py`
- Modify: `.gitignore`

- [ ] **Step 1: `git init` and an initial commit of the untouched project**

```bash
git init
git add -A
git commit -m "chore: snapshot of v1 before restructure"
```

- [ ] **Step 2: Move legacy code and copy textures** with the `git mv` / copy mapping above. Leave the oddly named images (two personal images, the screenshot) in `legacy/` for the owner to sort out.

- [ ] **Step 3: Write `pyproject.toml`**

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "spacesim"
version = "0.3.0"
requires-python = ">=3.11"
dependencies = ["numpy>=1.26", "tomli-w>=1.0"]

[project.optional-dependencies]
tle = ["skyfield>=1.46"]
dev = ["pytest>=8", "ruff>=0.6"]

[project.scripts]
spacesim-cli = "spacesim.cli:main"

[tool.hatch.build.targets.wheel]
packages = ["src/spacesim"]

[tool.pytest.ini_options]
testpaths = ["tests"]
markers = ["gl: needs an OpenGL context"]

[tool.ruff]
line-length = 100
target-version = "py311"
extend-exclude = ["legacy"]
```

Append to `.gitignore`: `.venv/`, `*.egg-info/`, `.pytest_cache/`, `.ruff_cache/`.

- [ ] **Step 4: Write the failing test** `tests/test_package.py`

```python
import spacesim

def test_version():
    assert spacesim.__version__ == "0.3.0"
```

- [ ] **Step 5: Run it and check that it fails**: `pip install -e ".[dev]"` then `pytest`. Expected: FAIL (`ModuleNotFoundError` or missing `__version__`).

- [ ] **Step 6: Create `src/spacesim/__init__.py`** with `__version__ = "0.3.0"`, and an empty `src/spacesim/core/__init__.py`.

- [ ] **Step 7: Verify**: `pytest && ruff check .`. Expected: 1 passed, no lint errors.

- [ ] **Step 8: Commit**: `git add -A && git commit -m "chore: move v1 to legacy/, add spacesim package skeleton"`

---

### Task 2: Units and quantity parsing

**Files:**
- Create: `src/spacesim/core/units.py`
- Test: `tests/core/test_units.py`

**Interfaces:**
- Produces: these constants, used everywhere:
  - `G = 6.67430e-11`, `C = 299_792_458.0`
  - `AU = 1.495978707e11`, `KM = 1e3`
  - `MINUTE = 60.0`, `HOUR = 3600.0`, `DAY = 86400.0`, `YEAR = 365.25 * DAY`
  - `DEG = math.pi / 180`
  - `M_SUN = 1.98847e30`, `M_EARTH = 5.9722e24`, `M_MOON = 7.342e22`, `R_EARTH = 6.3781e6`
- Produces: `parse_quantity(value: float | int | str, default_unit: str) -> float`. It returns SI (or radians). A bare number is read in `default_unit`. A string is `"<number> <unit>"` (or just `"<number>"`) and must have the same dimension as `default_unit`.
- Unit table (dimension, factor):
  - length: `m`, `km`, `AU`/`au`
  - mass: `kg`, `Msun`, `Mearth`
  - time: `s`, `min`, `h`, `d`/`day`/`days`, `yr`/`year`/`years`
  - angle: `deg`, `rad`

- [ ] **Step 1: Write the failing tests**

```python
import math, pytest
from spacesim.core.units import parse_quantity, AU, M_SUN, DAY

def test_number_uses_default_unit():
    assert parse_quantity(51.6, "deg") == pytest.approx(math.radians(51.6))
    assert parse_quantity(7, "m") == 7.0

def test_string_with_unit():
    assert parse_quantity("384400 km", "m") == pytest.approx(3.844e8)
    assert parse_quantity("1 AU", "m") == AU
    assert parse_quantity("2 Msun", "kg") == pytest.approx(2 * M_SUN)
    assert parse_quantity("1.5 days", "s") == pytest.approx(1.5 * DAY)
    assert parse_quantity("5.97e24", "kg") == pytest.approx(5.97e24)

def test_unknown_unit_raises():
    with pytest.raises(ValueError, match="unknown unit 'parsec'"):
        parse_quantity("3 parsec", "m")

def test_dimension_mismatch_raises():
    with pytest.raises(ValueError, match="expected length"):
        parse_quantity("5 kg", "m")
```

- [ ] **Step 2: Run** `pytest tests/core/test_units.py -v`. Expected: FAIL (module not found).
- [ ] **Step 3: Implement `units.py`.** The unit table is a dict mapping unit → `(dimension, factor)`. Split strings on whitespace, at most 2 parts.
- [ ] **Step 4: Run** the same command. Expected: 4 passed.
- [ ] **Step 5: Commit**: `git commit -am "feat(core): units and parse_quantity"` (add the new files first).

---

### Task 3: Bodies and World

**Files:**
- Create: `src/spacesim/core/bodies.py`, `src/spacesim/core/world.py`
- Test: `tests/core/test_world.py`

**Interfaces:**
- Consumes: `units.G`, `units.C`
- Produces (`bodies.py`):
  - `class BodyKind(StrEnum)` with members `STAR="star"`, `PLANET="planet"`, `MOON="moon"`, `SATELLITE="satellite"`, `ASTEROID="asteroid"`, `BLACK_HOLE="black_hole"`.
  - `TEST_PARTICLE_KINDS = frozenset({BodyKind.SATELLITE, BodyKind.ASTEROID})`
  - `def schwarzschild_radius(mass: float) -> float`, computed as `2*G*mass/C**2`.
  - `@dataclass class Body` with fields:
    - `name: str`, `kind: BodyKind`, `mass: float`, `radius: float = 0.0`
    - `parent_id: int | None = None`
    - `color: tuple[float, float, float] = (1.0, 1.0, 1.0)`
    - `texture: str | None = None`
    - `rotation_period: float = 0.0`
    - `id: int = -1` (assigned by `World.add`)
  - `Body` properties: `mu -> float` (G·mass) and `is_massive -> bool` (kind not in `TEST_PARTICLE_KINDS` and mass > 0).
  - `__post_init__` coerces a `str` kind to `BodyKind`, raises `ValueError` for negative mass or radius, and sets `radius = schwarzschild_radius(mass)` for a `BLACK_HOLE` whose radius is ≤ 0.
- Produces (`world.py`), `class World`:
  - attributes `time: float`, `bodies: list[Body]`, `pos: np.ndarray (N,3)`, `vel: np.ndarray (N,3)`, `acc_cache: np.ndarray | None`
  - `add(body: Body, pos, vel) -> int` assigns the next id (starting at 0, never reused) and returns it.
  - `remove(body_id: int) -> Body`. Children of the removed body get `parent_id` = the removed body's `parent_id`.
  - `index_of(body_id: int) -> int` (raises `KeyError`), `get(body_id: int) -> Body`, `find(name: str) -> Body | None`, `children_of(body_id: int) -> list[Body]`
  - properties `mu: np.ndarray (N,)`, `massive: np.ndarray (N,) bool`, `radius: np.ndarray (N,)`
  - `__len__`
  - `add`, `remove` and any change to mass set `acc_cache = None`.
  - Mass changes go through `set_mass(body_id: int, mass: float) -> None`, which also recomputes a black hole's radius.

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np, pytest
from spacesim.core.bodies import Body, BodyKind, schwarzschild_radius
from spacesim.core.world import World
from spacesim.core.units import M_EARTH, M_SUN

def test_ids_are_stable_and_never_reused():
    w = World()
    a = w.add(Body("A", "planet", M_EARTH, 1.0), [0, 0, 0], [0, 0, 0])
    b = w.add(Body("B", "satellite", 100.0, 1.0), [1, 0, 0], [0, 0, 0])
    w.remove(a)
    c = w.add(Body("C", "satellite", 100.0, 1.0), [2, 0, 0], [0, 0, 0])
    assert (a, b, c) == (0, 1, 2)
    assert w.index_of(b) == 0 and w.index_of(c) == 1
    assert w.pos.shape == (2, 3) and w.pos[w.index_of(c)][0] == 2.0
    with pytest.raises(KeyError):
        w.index_of(a)

def test_massive_mask_and_mu():
    w = World()
    w.add(Body("Earth", BodyKind.PLANET, M_EARTH, 6.4e6), [0, 0, 0], [0, 0, 0])
    w.add(Body("ISS", BodyKind.SATELLITE, 4.2e5, 50.0), [7e6, 0, 0], [0, 0, 0])
    assert w.massive.tolist() == [True, False]
    assert w.mu[0] == pytest.approx(3.986e14, rel=1e-3)

def test_black_hole_gets_schwarzschild_radius():
    bh = Body("BH", "black_hole", 10 * M_SUN)
    assert bh.radius == pytest.approx(schwarzschild_radius(10 * M_SUN))
    assert bh.radius == pytest.approx(29_532, rel=1e-3)

def test_remove_parent_reparents_children_to_grandparent():  # Review Focus 5
    w = World()
    p = w.add(Body("Planet", "planet", M_EARTH, 1.0), [0, 0, 0], [0, 0, 0])
    m = w.add(Body("Moon", "moon", 7e22, 1.0, parent_id=p), [1e8, 0, 0], [0, 0, 0])
    s = w.add(Body("Probe", "satellite", 1.0, 1.0, parent_id=m), [1.01e8, 0, 0], [0, 0, 0])
    w.remove(m)
    assert w.get(s).parent_id == p

def test_negative_mass_rejected():
    with pytest.raises(ValueError):
        Body("X", "planet", -1.0, 1.0)
```

- [ ] **Step 2: Run** `pytest tests/core/test_world.py -v`. Expected: FAIL (import error).
- [ ] **Step 3: Implement `bodies.py` and `world.py`.** Keep an `_index: dict[int, int]` from id to row and rebuild it on remove. Grow the arrays with `np.vstack` (adding a body is rare).
- [ ] **Step 4: Run.** Expected: 5 passed.
- [ ] **Step 5: Commit**: `git commit -m "feat(core): Body, BodyKind and World with stable ids"`

---

### Task 4: Kepler maths

**Files:**
- Create: `src/spacesim/core/kepler.py`
- Test: `tests/core/test_kepler.py`

**Interfaces:**
- Produces: `@dataclass(frozen=True) class OrbitalElements` with fields `p: float` (semi-latus rectum, m), `e: float`, `i: float`, `raan: float`, `argp: float`, `nu: float` (radians).
  - classmethod `from_a(a, e, i=0.0, raan=0.0, argp=0.0, nu=0.0)`. It computes `p = a*(1-e**2)` and raises `ValueError` unless `(a > 0 and 0 <= e < 1)` or `(a < 0 and e > 1)`.
  - property `is_open -> bool`, defined as `e >= 1 - 1e-12`. Every "e ≥ 1" below means `is_open`.
  - properties: `a` (`p/(1-e**2)`, or `math.inf` if `abs(1-e) < 1e-12`), `periapsis` (`p/(1+e)`), `apoapsis` (`p/(1-e)` if not open, else `math.inf`)
  - method `period(mu) -> float` (`math.inf` if open)
- Produces:
  - `solve_kepler(M: float, e: float, tol: float = 1e-12) -> float`: eccentric anomaly for an ellipse, using Newton iteration starting from `E0 = M if e < 0.8 else pi`, with at most 50 iterations.
  - `mean_to_true(M: float, e: float) -> float` and `true_to_mean(nu: float, e: float) -> float`: elliptic only, `ValueError` if e ≥ 1.
  - `elements_to_state(mu: float, el: OrbitalElements) -> tuple[np.ndarray, np.ndarray]`: position and velocity relative to the focus, from the perifocal frame rotated by `Rz(raan)·Rx(i)·Rz(argp)`.
  - `state_to_elements(mu: float, r, v) -> OrbitalElements`. Uses `p = |h|²/mu`.
    - **Singular cases** (tolerance `1e-10`): if i ≈ 0, `raan = 0`. If e ≈ 0, `argp = 0` and `nu` is the argument of latitude (or the true longitude when i ≈ 0 too). If i ≈ 0 and e > 0, `argp` is the longitude of periapsis measured from +x.
    - All angles are wrapped to `[0, 2π)`.
  - `conic_points(el: OrbitalElements, n: int = 256, max_radius: float | None = None) -> np.ndarray (n,3)`: points on the orbit relative to the focus.
    - Ellipse: `nu` evenly spaced over `[0, 2π)`.
    - Open orbit (e ≥ 1): `nu` over `[-ν_max, ν_max]`, where `ν_max = min(acos(-1/e) - 1e-3, acos((p/R - 1)/e))` and `R = max_radius or 20 * periapsis`.

Test helpers: `MU = 3.986004418e14`.

- [ ] **Step 1: Write the failing tests**

```python
import math, numpy as np, pytest
from spacesim.core.kepler import (OrbitalElements, solve_kepler, elements_to_state,
                                  state_to_elements, conic_points, mean_to_true, true_to_mean)
MU = 3.986004418e14

def test_circular_equatorial_state():
    r, v = elements_to_state(MU, OrbitalElements.from_a(7e6, 0.0))
    np.testing.assert_allclose(r, [7e6, 0, 0], atol=1e-6)
    np.testing.assert_allclose(v, [0, math.sqrt(MU / 7e6), 0], rtol=1e-12)

@pytest.mark.parametrize("M,e", [(1.0, 0.5), (0.01, 0.99), (3.0, 0.0), (6.2, 0.7)])
def test_solve_kepler(M, e):
    E = solve_kepler(M, e)
    assert E - e * math.sin(E) == pytest.approx(M, abs=1e-12)

def test_mean_true_round_trip():
    assert true_to_mean(mean_to_true(2.0, 0.6), 0.6) == pytest.approx(2.0, abs=1e-12)

def test_generic_round_trip():
    el = OrbitalElements.from_a(1e7, 0.3, i=0.5, raan=1.0, argp=2.0, nu=2.5)
    back = state_to_elements(MU, *elements_to_state(MU, el))
    for f in ("p", "e", "i", "raan", "argp", "nu"):
        assert getattr(back, f) == pytest.approx(getattr(el, f), rel=1e-9, abs=1e-9)

def test_vis_viva():
    el = OrbitalElements.from_a(2e7, 0.4, i=0.3, nu=1.0)
    r, v = elements_to_state(MU, el)
    assert np.dot(v, v) == pytest.approx(MU * (2 / np.linalg.norm(r) - 1 / el.a), rel=1e-12)

def test_circular_equatorial_round_trip_has_no_nan():  # Review Focus 1
    back = state_to_elements(MU, *elements_to_state(MU, OrbitalElements.from_a(7e6, 0.0, nu=1.2)))
    assert back.e < 1e-10 and back.i < 1e-10 and back.raan == 0.0 and back.argp == 0.0
    assert back.nu == pytest.approx(1.2, abs=1e-9)

def test_circular_inclined_round_trip():  # Review Focus 1
    el = OrbitalElements.from_a(7e6, 0.0, i=0.9, raan=0.4, nu=0.7)
    back = state_to_elements(MU, *elements_to_state(MU, el))
    assert back.argp == 0.0
    assert back.raan == pytest.approx(0.4, abs=1e-9) and back.nu == pytest.approx(0.7, abs=1e-9)

@pytest.mark.parametrize("factor", [1.0, 1.5])  # parabolic and hyperbolic, Review Focus 2
def test_escape_trajectory_is_finite(factor):
    r = np.array([7e6, 0, 0]); v = np.array([0, factor * math.sqrt(2 * MU / 7e6), 0])
    el = state_to_elements(MU, r, v)
    assert el.e >= 1 - 1e-9 and el.period(MU) == math.inf and el.apoapsis == math.inf
    pts = conic_points(el, n=64)
    assert pts.shape == (64, 3) and np.isfinite(pts).all()
    assert np.linalg.norm(pts, axis=1).max() <= 20 * el.periapsis * 1.0001

def test_ellipse_conic_points_lie_on_orbit():
    el = OrbitalElements.from_a(1e7, 0.5, i=0.2)
    radii = np.linalg.norm(conic_points(el, 128), axis=1)
    assert radii.min() == pytest.approx(el.periapsis, rel=1e-3)
    assert radii.max() == pytest.approx(el.apoapsis, rel=1e-3)

def test_from_a_rejects_inconsistent():
    with pytest.raises(ValueError):
        OrbitalElements.from_a(-1e7, 0.5)
```

- [ ] **Step 2: Run** `pytest tests/core/test_kepler.py -v`. Expected: FAIL (import error).
- [ ] **Step 3: Implement `kepler.py`** following the interface notes. `nu` for the e ≈ 0 and i ≈ 0 cases comes from `atan2` of the position against the node vector or the +x axis.
- [ ] **Step 4: Run.** Expected: all pass.
- [ ] **Step 5: Commit**: `git commit -m "feat(core): Kepler elements <-> state, solver, conic sampling"`

---

### Task 5: Gravity and leapfrog integrator

**Files:**
- Create: `src/spacesim/core/gravity.py`, `src/spacesim/core/integrators.py`
- Test: `tests/core/test_gravity.py`, `tests/core/test_integrators.py`

**Interfaces:**
- Consumes: `World` (`pos`, `vel`, `mu`, `massive`, `acc_cache`), `kepler.elements_to_state`, `OrbitalElements`
- Produces:
  - `accelerations(pos: np.ndarray, mu: np.ndarray, massive: np.ndarray, softening: float = 0.0) -> np.ndarray (N,3)`. Only massive bodies are sources, and a body never pulls on itself (zero the self-pair terms; no NaN). Fully vectorised: `d = pos[massive][None] - pos[:, None]` with shape (N, M, 3).
  - `leapfrog(world: World, dt: float, softening: float = 0.0) -> None`. Kick-drift-kick that updates `world.pos` and `world.vel` in place and stores the final acceleration in `world.acc_cache` for the next call's first kick (it recomputes when the cache is `None`). It does **not** advance `world.time`; `Simulation.step` does that.

- [ ] **Step 1: Write the failing tests**

```python
# tests/core/test_gravity.py
import numpy as np, pytest
from spacesim.core.gravity import accelerations

def test_inverse_square_toward_source():
    pos = np.array([[0.0, 0, 0], [2.0, 0, 0]]); mu = np.array([8.0, 0.0])
    a = accelerations(pos, mu, np.array([True, False]))
    np.testing.assert_allclose(a[1], [-2.0, 0, 0])   # mu/d^2 = 8/4, toward origin
    np.testing.assert_allclose(a[0], [0, 0, 0])      # test particle does not pull

def test_mutual_attraction_and_no_nan():
    pos = np.array([[0.0, 0, 0], [1.0, 0, 0]]); mu = np.array([1.0, 3.0])
    a = accelerations(pos, mu, np.array([True, True]))
    assert np.isfinite(a).all()
    np.testing.assert_allclose(a, [[3.0, 0, 0], [-1.0, 0, 0]])
```

```python
# tests/core/test_integrators.py
import math, numpy as np, pytest
from spacesim.core.bodies import Body
from spacesim.core.world import World
from spacesim.core.integrators import leapfrog
from spacesim.core.kepler import OrbitalElements, elements_to_state
from spacesim.core.units import M_EARTH, G

def two_body(e):
    w = World()
    w.add(Body("Earth", "planet", M_EARTH, 6.4e6), [0, 0, 0], [0, 0, 0])
    el = OrbitalElements.from_a(1e7, e)
    r, v = elements_to_state(G * M_EARTH, el)
    w.add(Body("Sat", "satellite", 1.0, 1.0), r, v)
    return w, el.period(G * M_EARTH)

def specific_energy(w):
    r = np.linalg.norm(w.pos[1] - w.pos[0]); v = np.linalg.norm(w.vel[1] - w.vel[0])
    return v * v / 2 - G * M_EARTH / r

def test_circular_orbit_closes_after_one_period():
    w, T = two_body(0.0); start = w.pos[1].copy(); n = 2000
    for _ in range(n):
        leapfrog(w, T / n)
    assert np.linalg.norm(w.pos[1] - start) / 1e7 < 1e-3

def test_energy_bounded_over_ten_eccentric_orbits():
    w, T = two_body(0.5); e0 = specific_energy(w); n = 2000
    for _ in range(10 * n):
        leapfrog(w, T / n)
    assert abs((specific_energy(w) - e0) / e0) < 1e-4
```

- [ ] **Step 2: Run** `pytest tests/core/test_gravity.py tests/core/test_integrators.py -v`. Expected: FAIL (import error).
- [ ] **Step 3: Implement `accelerations` and `leapfrog`.**
- [ ] **Step 4: Run.** Expected: 4 passed, in under 5 s. If it is slower, the gravity code isn't vectorised.
- [ ] **Step 5: Commit**: `git commit -m "feat(core): vectorised gravity and leapfrog integrator"`

---

### Task 6: Sphere-of-influence hierarchy

**Files:**
- Create: `src/spacesim/core/hierarchy.py`
- Test: `tests/core/test_hierarchy.py`, `tests/conftest.py` (shared fixture)

**Interfaces:**
- Consumes: `World`, `Body.parent_id`, `kepler`
- Produces:
  - `soi_radius(world: World, body_id: int) -> float`, computed as `|r - r_parent| * (m / m_parent) ** 0.4`. Returns `math.inf` when `parent_id is None` or the parent is massless.
  - `find_primary(world: World, body_id: int) -> int | None`: among *massive* bodies other than this one whose SOI contains it, the one with the smallest SOI. `None` if there is no such body.
  - `osculating_elements(world: World, body_id: int) -> tuple[int, OrbitalElements] | None`: `(primary_id, elements)` relative to the primary, using `mu = G*(m_primary + m_body)`.
- Produces (`tests/conftest.py`): a fixture `sun_earth_moon_iss() -> World` holding Sun (at the origin), Earth (circular, 1 AU), Moon (circular, 3.844e8 m around Earth, `parent_id` = Earth) and ISS (circular, 6.778e6 m around Earth, `parent_id` = Earth). Velocities come from `elements_to_state`, added to the parent's velocity.

- [ ] **Step 1: Write the failing tests**

```python
import math, pytest
from spacesim.core.hierarchy import soi_radius, find_primary, osculating_elements

def ids(w):
    return {b.name: b.id for b in w.bodies}

def test_earth_soi(sun_earth_moon_iss):
    w = sun_earth_moon_iss
    assert soi_radius(w, ids(w)["Earth"]) == pytest.approx(9.24e8, rel=0.02)
    assert soi_radius(w, ids(w)["Sun"]) == math.inf

def test_primaries(sun_earth_moon_iss):
    w = sun_earth_moon_iss; n = ids(w)
    assert find_primary(w, n["Moon"]) == n["Earth"]   # even though the Sun pulls harder
    assert find_primary(w, n["ISS"]) == n["Earth"]
    assert find_primary(w, n["Earth"]) == n["Sun"]
    assert find_primary(w, n["Sun"]) is None

def test_osculating_elements_of_iss(sun_earth_moon_iss):
    w = sun_earth_moon_iss
    primary, el = osculating_elements(w, ids(w)["ISS"])
    assert primary == ids(w)["Earth"]
    assert el.a == pytest.approx(6.778e6, rel=1e-6) and el.e < 1e-6
```

- [ ] **Step 2: Run** `pytest tests/core/test_hierarchy.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement the fixture and `hierarchy.py`.**
- [ ] **Step 4: Run.** Expected: 3 passed.
- [ ] **Step 5: Commit**: `git commit -m "feat(core): sphere of influence and primary detection"`

---

### Task 7: Collisions

**Files:**
- Create: `src/spacesim/core/collisions.py`
- Test: `tests/core/test_collisions.py`

**Interfaces:**
- Consumes: `World.remove`, `World.set_mass`, `World.radius`, `World.massive`
- Produces:
  - `@dataclass(frozen=True) class CollisionEvent` with fields `time: float`, `absorber_id: int`, `absorbed_id: int`, `absorber_name: str`, `absorbed_name: str`.
  - `resolve_collisions(world: World) -> list[CollisionEvent]`.
    - Considers only pairs with at least one massive body whose distance is less than `r_i + r_j`. Pairs are processed nearest first, and a body already absorbed in this pass is skipped.
    - The absorber is the heavier massive body.
    - A massive absorbed body merges: masses add, momentum is conserved, the position moves to the centre of mass, and the absorber's radius becomes `(r1³+r2³)^(1/3)` (black holes get it from `set_mass` instead).
    - A test-particle absorbed body is simply removed.
    - Event time is `world.time`.

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np, pytest
from spacesim.core.bodies import Body, schwarzschild_radius
from spacesim.core.world import World
from spacesim.core.collisions import resolve_collisions
from spacesim.core.units import M_EARTH, M_SUN

def test_satellite_impacts_planet():  # Review Focus 3
    w = World()
    e = w.add(Body("Earth", "planet", M_EARTH, 6.4e6), [0, 0, 0], [0, 0, 0])
    s = w.add(Body("Sat", "satellite", 500.0, 2.0), [6.3e6, 0, 0], [0, 7000, 0])
    events = resolve_collisions(w)
    assert [(ev.absorber_id, ev.absorbed_id) for ev in events] == [(e, s)]
    assert len(w) == 1 and w.get(e).mass == M_EARTH
    assert np.isfinite(w.pos).all() and np.isfinite(w.vel).all()

def test_massive_merge_conserves_momentum():
    w = World()
    a = w.add(Body("A", "planet", 3.0e24, 1e6), [0, 0, 0], [1, 0, 0])
    w.add(Body("B", "planet", 1.0e24, 1e6), [1.5e6, 0, 0], [-1, 0, 0])
    p0 = (w.vel * w.mu[:, None]).sum(axis=0)
    resolve_collisions(w)
    assert len(w) == 1 and w.get(a).mass == pytest.approx(4.0e24)
    np.testing.assert_allclose(w.vel[0] * w.mu[0], p0, rtol=1e-12)
    assert w.get(a).radius == pytest.approx((2e18) ** (1 / 3))

def test_black_hole_grows():
    w = World()
    bh = w.add(Body("BH", "black_hole", 5 * M_SUN), [0, 0, 0], [0, 0, 0])
    w.add(Body("Star", "star", M_SUN, 7e8), [1e8, 0, 0], [0, 0, 0])
    resolve_collisions(w)
    assert w.get(bh).radius == pytest.approx(schwarzschild_radius(6 * M_SUN))

def test_two_test_particles_never_collide():
    w = World()
    w.add(Body("S1", "satellite", 1, 10), [0, 0, 0], [0, 0, 0])
    w.add(Body("S2", "satellite", 1, 10), [1, 0, 0], [0, 0, 0])
    assert resolve_collisions(w) == [] and len(w) == 2
```

- [ ] **Step 2: Run** `pytest tests/core/test_collisions.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `resolve_collisions`.** Find candidate pairs with the vectorised massive × all distance matrix, then resolve them in a Python loop (collisions are rare).
- [ ] **Step 4: Run.** Expected: 4 passed.
- [ ] **Step 5: Commit**: `git commit -m "feat(core): collision merge/absorb/impact"`

---

### Task 8: Simulation clock and time warp

**Files:**
- Create: `src/spacesim/core/simulation.py`
- Test: `tests/core/test_simulation.py`

**Interfaces:**
- Consumes: `leapfrog`, `resolve_collisions`, `CollisionEvent`, `World`
- Produces: `class Simulation`
  - `__init__(self, world: World, max_dt: float = 10.0, max_substeps: int = 500, softening: float = 0.0)`
  - public attributes:
    - `world`
    - `time_warp: float = 1.0`
    - `paused: bool = False`
    - `events: list[CollisionEvent]` (appended to, never cleared by the engine)
    - `warp_limited: bool`
    - `effective_warp: float`
  - `step(dt: float) -> None` runs `leapfrog`, then `world.time += dt`, then `resolve_collisions`, appending any events.
  - `advance(real_seconds: float) -> int` returns the number of substeps taken.
    - `real_seconds` is clamped to `[0, 0.25]`.
    - `want = real_seconds * time_warp` and `n = ceil(want / max_dt)`.
    - If `n <= max_substeps`, it takes n steps of `want/n`. Otherwise it takes `max_substeps` steps of `max_dt` and sets `warp_limited = True`.
    - It sets `effective_warp = simulated / real_seconds` (0 when paused or when `real_seconds == 0`).
    - When paused it returns 0.
  - `total_energy() -> float`: kinetic energy plus pairwise potential energy of the **massive** bodies only. Test particles are excluded.

- [ ] **Step 1: Write the failing tests**

```python
import pytest
from spacesim.core.simulation import Simulation
# reuse two_body from test_integrators via import, or copy it locally

def make_sim(**kw):
    from tests.core.test_integrators import two_body
    w, _ = two_body(0.0)
    return Simulation(w, **kw)

def test_advance_substeps():
    sim = make_sim(max_dt=10.0); sim.time_warp = 1000
    assert sim.advance(0.016) == 2
    assert sim.world.time == pytest.approx(16.0)
    assert not sim.warp_limited and sim.effective_warp == pytest.approx(1000)

def test_absurd_warp_is_capped_not_frozen():  # Review Focus 4
    sim = make_sim(max_dt=10.0, max_substeps=50); sim.time_warp = 1e12
    assert sim.advance(0.016) == 50
    assert sim.warp_limited and sim.world.time == pytest.approx(500.0)

def test_paused_does_nothing():
    sim = make_sim(); sim.paused = True
    assert sim.advance(0.016) == 0 and sim.world.time == 0.0

def test_long_frame_is_clamped():
    sim = make_sim(max_dt=10.0); sim.time_warp = 100
    sim.advance(5.0)
    assert sim.world.time == pytest.approx(25.0)
```
- [ ] **Step 2: Run** `pytest tests/core/test_simulation.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `Simulation`.**
- [ ] **Step 4: Run.** Expected: 4 passed.
- [ ] **Step 5: Commit**: `git commit -m "feat(core): Simulation clock with capped time warp"`

---

### Task 9: TOML scenarios and bundled scenario files

**Files:**
- Create: `src/spacesim/core/scenario.py`, `scenarios/earth_moon.toml`, `scenarios/solar_system.toml`, `scenarios/black_hole_flyby.toml`
- Test: `tests/core/test_scenario.py`

**Interfaces:**
- Consumes: `parse_quantity`, `Body`, `World`, `OrbitalElements`, `elements_to_state`, `mean_to_true`, `Simulation`
- Produces:
  - `class ScenarioError(ValueError)`. Messages always name the body: `"body 'X': ..."`.
  - `@dataclass class Scenario` with fields `name: str`, `description: str`, `simulation: Simulation`.
  - `loads_scenario(text: str) -> Scenario` and `load_scenario(path: str | Path) -> Scenario`.
  - `dumps_scenario(scenario: Scenario) -> str` and `save_scenario(scenario: Scenario, path: str | Path) -> None`.
- File format:
  - Top level:
    - `name` (required)
    - `description = ""`
    - `time = 0` (seconds)
    - `max_dt = "10 s"`
    - `max_substeps = 500`
    - `barycentric = true` (after building, shift positions and velocities so the massive bodies' centre of mass is at rest at the origin)
  - Each `[[body]]`:
    - `name`, `kind`, `mass` (required)
    - `radius` (required unless kind is `black_hole`)
    - `parent` (a name)
    - `color = [r, g, b]`, `texture`, `rotation_period`
    - **either** `orbit = {a, e=0, i=0, raan=0, argp=0, nu | M}` (lengths default to m, angles to deg; `nu` and `M` are mutually exclusive, default `nu = 0`), **or** `state = {pos = [..], vel = [..]}` (m and m/s, relative to the parent).
  - A body with a parent needs `orbit` or `state`. A root body with neither sits at the origin at rest.
  - The orbit uses `mu = G*(m_parent + m_body)`, and the resulting state is added to the parent's state.
  - Bodies may appear in any order; they are resolved by walking up the parent chain.
- Errors (`ScenarioError`): unknown parent, parent cycle, duplicate name, missing required key, bad kind, both `orbit` and `state`, both `nu` and `M`, and any `ValueError` from `parse_quantity` or `from_a`, rewrapped with the body name.
- `dumps_scenario` writes `barycentric = false`, the current `time`, and each body with `parent` (by name) and `state` relative to its parent. That makes the file round-trip exactly.

Scenario contents:

- `earth_moon.toml` (`max_dt = "10 s"`):
  - Earth: `planet`, `5.9722e24 kg`, radius `6371 km`, texture `earth_day.jpg`, rotation_period `86164 s`
  - Moon: parent Earth, `moon`, `7.342e22 kg`, radius `1737.4 km`, `a = "384400 km"`, `e = 0.0549`, `i = 5.145`, texture `moon.jpg`
  - ISS: satellite, `4.2e5 kg`, radius `50 m`, `a = "6778 km"`, `e = 0.0005`, `i = 51.6`
  - GPS-1: satellite, `a = "26560 km"`, `i = 55`
  - GEO-1: satellite, `a = "42164 km"`
  - Lunar Orbiter: satellite, **parent Moon**, `a = "1900 km"`, `i = 90`
- `solar_system.toml` (`max_dt = "1 h"`, ecliptic J2000; Sun `1.98847e30 kg`, radius `695700 km`, texture `sun.jpg`). Planets use `a` in AU and `i`, `raan`, `argp`, `M` in degrees:

| name | mass kg | radius km | a AU | e | i | raan | argp | M |
|---|---|---|---|---|---|---|---|---|
| Mercury | 3.3011e23 | 2439.7 | 0.38709927 | 0.20563593 | 7.00497902 | 48.33076593 | 29.12703035 | 174.79252722 |
| Venus | 4.8675e24 | 6051.8 | 0.72333566 | 0.00677672 | 3.39467605 | 76.67984255 | 54.92262463 | 50.37663232 |
| Earth | 5.9722e24 | 6371.0 | 1.00000261 | 0.01671123 | 0 | 0 | 102.93768193 | 357.52688973 |
| Mars | 6.4171e23 | 3389.5 | 1.52371034 | 0.09339410 | 1.84969142 | 49.55953891 | 286.49683150 | 19.39019754 |
| Jupiter | 1.89819e27 | 69911 | 5.20288700 | 0.04838624 | 1.30439695 | 100.47390909 | 274.25457074 | 19.66796068 |
| Saturn | 5.6834e26 | 58232 | 9.53667594 | 0.05386179 | 2.48599187 | 113.66242448 | 338.93645383 | 317.35536592 |
| Uranus | 8.6810e25 | 25362 | 19.18916464 | 0.04725744 | 0.77263783 | 74.01692503 | 96.93735127 | 142.28382821 |
| Neptune | 1.02413e26 | 24622 | 30.06992276 | 0.00859048 | 1.77004347 | 131.78422574 | 273.18053653 | 259.91520804 |

  Also add the Moon around Earth, as in `earth_moon.toml`. Earth uses `earth_day.jpg`; give the other planets distinct `color` values.
- `black_hole_flyby.toml` (`max_dt = "1 h"`):
  - star "Ember": `1 Msun`, radius `696000 km`
  - three planets on circular orbits at `0.5 AU`, `1 AU` and `2 AU`, each `1 Mearth`, radius `6371 km`
  - `black_hole` "Abyss": `5 Msun`, parent Ember, `state = {pos = [-2.244e12, 4.488e11, 0], vel = [30000, 0, 0]}`

- [ ] **Step 1: Write the failing tests**

```python
import math, pathlib, numpy as np, pytest
from spacesim.core.scenario import loads_scenario, load_scenario, dumps_scenario, ScenarioError
from spacesim.core.hierarchy import find_primary

MINI = '''
name = "mini"
[[body]]
name = "Moonlet"
kind = "satellite"
mass = 1
radius = "1 m"
parent = "Earth"
orbit = { a = "7000 km" }
[[body]]
name = "Earth"
kind = "planet"
mass = "1 Mearth"
radius = "6371 km"
'''

def test_children_may_precede_parents_and_are_placed_correctly():
    w = loads_scenario(MINI).simulation.world
    e, m = w.find("Earth"), w.find("Moonlet")
    d = np.linalg.norm(w.pos[w.index_of(m.id)] - w.pos[w.index_of(e.id)])
    assert d == pytest.approx(7.0e6) and m.parent_id == e.id

def test_barycentric_frame_has_zero_momentum():
    w = load_scenario("scenarios/earth_moon.toml").simulation.world
    p = (w.vel[w.massive] * w.mu[w.massive][:, None]).sum(axis=0)
    assert np.linalg.norm(p) / (w.mu[w.massive].sum() * 1000) < 1e-12

@pytest.mark.parametrize("bad,match", [
    (MINI.replace('parent = "Earth"', 'parent = "Mars"'), "body 'Moonlet': unknown parent 'Mars'"),
    (MINI.replace('kind = "planet"', 'kind = "planet"\nparent = "Moonlet"\norbit = {a = "1 AU"}'), "cycle"),
    (MINI.replace('kind = "satellite"', 'kind = "comet"'), "body 'Moonlet': unknown kind 'comet'"),
    (MINI.replace('mass = 1\n', ''), "body 'Moonlet': missing 'mass'"),
    (MINI.replace('orbit = { a = "7000 km" }', 'orbit = { a = "7000 parsec" }'), "body 'Moonlet'"),
])
def test_errors_name_the_body(bad, match):
    with pytest.raises(ScenarioError, match=match):
        loads_scenario(bad)

def test_round_trip_preserves_state():
    sc = load_scenario("scenarios/earth_moon.toml"); sc.simulation.advance(0.1)
    again = loads_scenario(dumps_scenario(sc))
    np.testing.assert_allclose(again.simulation.world.pos, sc.simulation.world.pos, rtol=1e-12, atol=1e-6)
    assert again.simulation.world.time == sc.simulation.world.time

def test_lunar_orbiter_primary_is_moon():
    w = load_scenario("scenarios/earth_moon.toml").simulation.world
    assert find_primary(w, w.find("Lunar Orbiter").id) == w.find("Moon").id

@pytest.mark.parametrize("path", sorted(pathlib.Path("scenarios").glob("*.toml")))
def test_every_bundled_scenario_runs(path):
    sim = load_scenario(path).simulation; sim.time_warp = 1e5
    for _ in range(50):
        sim.advance(0.016)
    assert np.isfinite(sim.world.pos).all()
```

- [ ] **Step 2: Run** `pytest tests/core/test_scenario.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `scenario.py` and write the three scenario files.**
- [ ] **Step 4: Run** `pytest -v`. Expected: the whole suite passes.
- [ ] **Step 5: Commit**: `git commit -m "feat(core): TOML scenarios + earth_moon, solar_system, black_hole_flyby"`

---

### Task 10: Headless CLI and README

**Files:**
- Create: `src/spacesim/cli.py`, `src/spacesim/__main__.py` (calls `cli.main`)
- Modify: `README.md` (full rewrite)
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: `load_scenario`, `ScenarioError`, `osculating_elements`, `Simulation`
- Produces: `main(argv: list[str] | None = None) -> int`, with the subcommand `run PATH [--days D=1.0] [--warp W=1e5]`.
  - It advances in frames of `1/60` s of real time until `world.time >= days*DAY`.
  - Then it prints one line per body: `name`, primary name (or `-`), distance to primary in km, `e`, and period in days (`inf` for open orbits).
  - The last two lines are `collisions: <n>` and `energy drift: <relative, %.2e>`.
  - It returns 0 on success. On `ScenarioError` or a missing file it prints `error: <message>` to stderr and returns 2.

- [ ] **Step 1: Write the failing tests**

```python
from spacesim.cli import main

def test_run_earth_moon(capsys):
    assert main(["run", "scenarios/earth_moon.toml", "--days", "0.5"]) == 0
    out = capsys.readouterr().out
    assert "Lunar Orbiter" in out and "Moon" in out and "energy drift:" in out

def test_missing_file_returns_2(capsys):
    assert main(["run", "nope.toml"]) == 2
    assert "error:" in capsys.readouterr().err
```

- [ ] **Step 2: Run** `pytest tests/test_cli.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `cli.py` with `argparse`.**
- [ ] **Step 4: Run** `pytest -v && ruff check .`. Expected: everything passes.
- [ ] **Step 5: Rewrite `README.md`.** Cover: what the project is, `pip install -e ".[dev]"`, `python -m spacesim run scenarios/earth_moon.toml --days 30`, a commented sample `[[body]]` showing how to write a scenario, the project layout from the spec, and "the old version is in `legacy/` until Phase 2 replaces it".
- [ ] **Step 6: Manually check the solar system**: `python -m spacesim run scenarios/solar_system.toml --days 365`. Expected: Earth's period is about 365 days, the Moon's primary is Earth, and the energy drift is below 1e-6.
- [ ] **Step 7: Commit**: `git commit -m "feat: headless CLI and new README"`
