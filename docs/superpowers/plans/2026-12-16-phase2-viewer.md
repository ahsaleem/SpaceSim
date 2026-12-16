# Phase 2: Viewer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Prerequisite:** Phase 1 (`2026-12-16-phase1-core-engine.md`) is merged.

**Goal:** A desktop app (`spacesim`) that renders any scenario at any scale: textured, lit planets, glowing stars, orbit lines, trails, labels and click-to-select. It has dockable panels to inspect bodies, add and remove them, control time warp, and open or save scenarios. When this phase ends, v1's features are matched and `legacy/` is deleted.

**Architecture:**
- `spacesim.render`: ModernGL draws into an offscreen framebuffer, using a floating origin (the camera target) and a logarithmic depth buffer.
- `spacesim.app`: imgui-bundle (hello_imgui runner, docking) shows that framebuffer in a "Viewport" window next to the panels.
- All app logic that isn't drawing lives in `app/commands.py` as pure functions over `AppState`, so it can be unit-tested without a GPU. Camera and geometry maths is also pure NumPy.

**Tech Stack:** moderngl ≥ 5.10, imgui-bundle ≥ 1.6 (hello_imgui, portable_file_dialogs), Pillow ≥ 10, NumPy, `spacesim.core`.

**Spec:** `docs/superpowers/specs/2026-12-16-spacesim-v2-design.md`

## Global Constraints

- Everything from Phase 1's Global Constraints still applies. `spacesim.core` must not import from `render` or `app`.
- `spacesim.render` may import `core` but never `imgui_bundle`. `spacesim.app` may import both.
- OpenGL 3.3 core. Shaders live in `src/spacesim/render/shaders/*.glsl` and are loaded with `importlib.resources`.
- Matrices are row-major NumPy `float64` in the maths code. They are converted only at upload time, with `to_gl(m) = m.T.astype("f4").tobytes()`.
- Render-space unit = metre, relative to the camera target (floating origin), cast to float32 after subtracting.
- Depth uses a logarithmic depth buffer: `Fcoef = 2/log2(far+1)`, `far = 1e16`, `near = 1.0`, and every fragment shader writes `gl_FragDepth`.
- Textures are looked up by bare filename in `assets/textures/`.
- `pyproject.toml`: move `moderngl>=5.10`, `imgui-bundle>=1.6`, `pillow>=10` into `dependencies`, and add the script `spacesim = "spacesim.app.main:main"`.
- Tests that need a GL context are marked `@pytest.mark.gl` and skip when `moderngl.create_standalone_context()` raises.

## Review Focus

1. **A selected or focused body disappears** (removed, or absorbed in a collision). The selection is cleared and the camera re-targets the body's parent. There's no `KeyError` on the next frame (test in Task 6).
2. **The viewport is minimised or docked down to 0 px.** No framebuffer is created with zero size and nothing crashes (test in Task 4).
3. **A scenario names a texture file that doesn't exist.** The body is drawn in its `color`, one warning is logged, and nothing crashes (test in Task 4).
4. **Extreme zoom** (into a planet's surface, or out past Neptune). Camera distance is clamped to `[1.05 × target radius, 1e15 m]` (test in Task 2).
5. **Opening a broken scenario file.** The error appears in the status bar and the current simulation keeps running (test in Task 7).

---

### Task 1: App skeleton and GL integration spike

This task is deliberately first: it proves that ModernGL can draw into imgui-bundle's GL context before anything is built on that assumption.

**Files:**
- Modify: `pyproject.toml` (see Global Constraints)
- Create: `src/spacesim/app/__init__.py`, `src/spacesim/app/main.py`, `src/spacesim/render/__init__.py`
- Test: `tests/app/test_smoke.py`

**Interfaces:**
- Produces: `spacesim.app.main.main(argv: list[str] | None = None) -> int`, with arguments `[scenario=scenarios/earth_moon.toml] [--frames N]`. `--frames N` sets `runner_params.app_shall_exit = True` after N frames.
- Docking layout: a central "Viewport" area, "Bodies" on the left at 20% width, "Inspector" on the right at 25%, and "Time" and "Events" along the bottom at 20% height.
- Produces: in `post_init`, `ctx = moderngl.create_context()` binds to hello_imgui's current context. The Viewport window clears a 2-colour test framebuffer and shows it with `imgui.image(imgui.ImTextureRef(tex.glo), size, uv0=(0, 1), uv1=(1, 0))`.

- [ ] **Step 1: Write the failing test**

```python
import pytest
pytestmark = pytest.mark.gl

def test_app_runs_a_few_frames():
    from spacesim.app.main import main
    assert main(["scenarios/earth_moon.toml", "--frames", "5"]) == 0
```

- [ ] **Step 2: Run** `pytest tests/app/test_smoke.py -v`. Expected: FAIL (`ModuleNotFoundError`).
- [ ] **Step 3: Implement the runner, layout, ModernGL context and test framebuffer.** Request GL 3.3 core through `runner_params.renderer_backend_options` / `opengl_options`.
- [ ] **Step 4: Run** the test, then `spacesim` by hand. Expected: PASS, and a window appears with docked panels and a coloured viewport.
- [ ] **Step 5: Commit**: `git commit -m "feat(app): imgui-bundle shell with ModernGL viewport spike"`

---

### Task 2: Camera maths

**Files:**
- Create: `src/spacesim/render/camera.py`
- Test: `tests/render/test_camera.py`

**Interfaces:**
- Produces:
  - `look_at(eye, target, up) -> np.ndarray (4,4)` and `perspective(fov_y: float, aspect: float, near: float, far: float) -> np.ndarray (4,4)`, using OpenGL conventions (camera looks down −z).
  - `@dataclass class OrbitCamera` with fields:
    - `target_id: int | None = None`
    - `distance: float = 3e7`
    - `yaw: float = 0.6`
    - `pitch: float = 0.4`
    - `fov_y: float = math.radians(50)`
    - `min_distance: float = 1.0`
    - `max_distance: float = 1e15`
  - `OrbitCamera` methods:
    - `eye_offset() -> np.ndarray (3,)`: the eye position relative to the target. +z is up.
    - `view() -> np.ndarray`: `look_at(eye_offset(), 0, [0, 0, 1])`.
    - `projection(aspect) -> np.ndarray`: uses `near = 1.0`, `far = 1e16`.
    - `orbit(dx_px: float, dy_px: float) -> None`: 0.005 rad per pixel. Pitch is clamped to ±(π/2 − 0.01).
    - `zoom(wheel: float) -> None`: `distance *= 0.85 ** wheel`, clamped to the min/max distance.
    - `screen_ray(x, y, w, h) -> tuple[np.ndarray, np.ndarray]`: origin and unit direction in target-relative space.
  - `project_to_screen(points: np.ndarray (N,3), view, proj, w: int, h: int) -> tuple[np.ndarray (N,2), np.ndarray (N,) bool]`: pixel coordinates (origin top-left) and whether each point is in front of the camera.

- [ ] **Step 1: Write the failing tests**

```python
import math, numpy as np, pytest
from spacesim.render.camera import OrbitCamera, look_at, perspective, project_to_screen

def test_look_at_puts_target_on_negative_z():
    v = look_at(np.array([0, -10.0, 0]), np.zeros(3), np.array([0, 0, 1.0]))
    p = v @ np.array([0, 0, 0, 1.0])
    np.testing.assert_allclose(p[:3], [0, 0, -10], atol=1e-12)

def test_center_ray_points_at_target():
    cam = OrbitCamera(distance=1e7)
    o, d = cam.screen_ray(400, 300, 800, 600)
    np.testing.assert_allclose(o, cam.eye_offset())
    np.testing.assert_allclose(d, -cam.eye_offset() / 1e7, atol=1e-9)

def test_target_projects_to_screen_center():
    cam = OrbitCamera(distance=5e6)
    px, ok = project_to_screen(np.zeros((1, 3)), cam.view(), cam.projection(800 / 600), 800, 600)
    assert ok[0] and px[0] == pytest.approx([400, 300])

def test_zoom_is_clamped():  # Review Focus 4
    cam = OrbitCamera(distance=1e7, min_distance=6.7e6)
    cam.zoom(1000); assert cam.distance == 6.7e6
    cam.zoom(-1000); assert cam.distance == 1e15

def test_pitch_is_clamped():
    cam = OrbitCamera(); cam.orbit(0, 1e6)
    assert abs(cam.pitch) < math.pi / 2
```

- [ ] **Step 2: Run** `pytest tests/render/test_camera.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `camera.py`.**
- [ ] **Step 4: Run.** Expected: 5 passed.
- [ ] **Step 5: Commit**: `git commit -m "feat(render): orbit camera maths"`

---

### Task 3: Geometry helpers (mesh, floating origin, visible size, picking)

**Files:**
- Create: `src/spacesim/render/geometry.py`
- Test: `tests/render/test_geometry.py`

**Interfaces:**
- Produces:
  - `uv_sphere(stacks: int = 48, slices: int = 96) -> tuple[np.ndarray, np.ndarray]`: an `(V,8)` float32 array of `[x, y, z, nx, ny, nz, u, v]` for a unit sphere with +z as the pole, and a `(I,)` uint32 triangle index array.
  - `to_render_space(pos: np.ndarray (N,3) float64, origin: np.ndarray (3,) float64) -> np.ndarray (N,3) float32`
  - `display_radius(true_radius: np.ndarray, distance: np.ndarray, fov_y: float, viewport_h: int, min_px: float = 4.0) -> np.ndarray`, computed as `max(true_radius, min_px * 2 * distance * tan(fov_y/2) / viewport_h)`. `min_px = 0` means true scale.
  - `ray_sphere_pick(origin, direction, centers: np.ndarray (N,3), radii: np.ndarray (N,)) -> int | None`: the row of the nearest sphere hit in front of the ray origin.

- [ ] **Step 1: Write the failing tests**

```python
import math, numpy as np, pytest
from spacesim.render.geometry import uv_sphere, to_render_space, display_radius, ray_sphere_pick
from spacesim.core.units import AU

def test_uv_sphere_is_unit_and_indexed():
    v, i = uv_sphere(8, 16)
    np.testing.assert_allclose(np.linalg.norm(v[:, :3], axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(v[:, :3], v[:, 3:6], atol=1e-6)
    assert v.dtype == np.float32 and i.dtype == np.uint32 and i.max() < len(v) and len(i) % 3 == 0

def test_floating_origin_keeps_metre_precision_at_1_au():
    pos = np.array([[AU + 10.0, AU, 0.0]]); origin = np.array([AU, AU, 0.0])
    np.testing.assert_allclose(to_render_space(pos, origin), [[10.0, 0, 0]])

def test_tiny_far_body_gets_min_pixel_size_and_big_near_body_keeps_true_size():
    r = display_radius(np.array([50.0, 6.4e6]), np.array([1e7, 2e7]), math.radians(50), 600)
    per_px = 2 * 1e7 * math.tan(math.radians(25)) / 600
    assert r[0] == pytest.approx(4 * per_px) and r[1] == 6.4e6

def test_pick_nearest_hit_or_none():
    centers = np.array([[0, 0, -10.0], [0, 0, -5.0], [5, 0, -5.0]]); radii = np.array([1.0, 1.0, 1.0])
    assert ray_sphere_pick(np.zeros(3), np.array([0, 0, -1.0]), centers, radii) == 1
    assert ray_sphere_pick(np.zeros(3), np.array([0, 1.0, 0]), centers, radii) is None
```

- [ ] **Step 2: Run** `pytest tests/render/test_geometry.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `geometry.py`.**
- [ ] **Step 4: Run.** Expected: 4 passed.
- [ ] **Step 5: Commit**: `git commit -m "feat(render): sphere mesh, floating origin, display radius, picking"`

---

### Task 4: Body renderer (lit, textured, logarithmic depth)

**Files:**
- Create: `src/spacesim/render/renderer.py`, `src/spacesim/render/textures.py`, `src/spacesim/render/shaders/body.vert`, `src/spacesim/render/shaders/body.frag`, `src/spacesim/render/shaders/glow.vert`, `src/spacesim/render/shaders/glow.frag`
- Modify: `src/spacesim/app/main.py` (replace the spike framebuffer with `Renderer`, and build an `OrbitCamera` targeting the first `star`/`planet` in the scenario)
- Test: `tests/render/test_textures.py`, `tests/render/test_renderer_gl.py`

**Interfaces:**
- Consumes: `OrbitCamera`, `uv_sphere`, `to_render_space`, `display_radius`, `World`, `BodyKind`
- Produces:
  - `resolve_texture(name: str | None, search_dirs: list[Path]) -> Path | None`: pure; returns `None` for a missing file or for `None`.
  - `class TextureCache(ctx, search_dirs: list[Path] = [Path("assets/textures")])` with method `get(name: str | None) -> moderngl.Texture | None`. It loads with Pillow (RGB, flipped vertically, mipmapped), logs one warning per missing name, and caches both hits and misses.
  - `@dataclass class RenderOptions` with fields `show_orbits: bool = True`, `show_trails: bool = True`, `min_px: float = 4.0`, `exaggerate: bool = True` (if False, `min_px` is treated as 0).
  - `class Renderer(ctx)` with:
    - `render(world: World, camera: OrbitCamera, w: int, h: int, options: RenderOptions, selected_id: int | None) -> moderngl.Texture | None`. It returns `None` (and allocates nothing) when `w < 1 or h < 1`. It re-creates the framebuffer only when the size changes.
    - attribute `last_draw: dict[int, tuple[np.ndarray, float]]` mapping body_id → (render-space centre, displayed radius). Task 6's picking and labels use it.
- Shader rules:
  - Bodies of kind `star` are emissive, and also get an additive glow billboard sized at 4× their displayed radius.
  - Other bodies are lit by Lambert shading from up to 4 stars (uniform array of render-space positions plus a count), with ambient light at 0.04. A scenario with no star (e.g. `earth_moon.toml`) uses a single default directional light from +x.
  - If `texture` is `earth_day.jpg` and `earth_night.jpg` exists, the night texture is blended in by `smoothstep(0.0, -0.2, NdotL)`.
  - `black_hole`: solid black sphere plus an orange glow ring (a placeholder; lensing comes in Phase 4).
  - Rotation: the model matrix rotates about +z by `2π·time/rotation_period` when `rotation_period > 0`.
  - The selected body gets a rim highlight (`pow(1 - dot(N, V), 3)`, in cyan).

- [ ] **Step 1: Write the failing tests**

```python
# tests/render/test_textures.py
from pathlib import Path
from spacesim.render.textures import resolve_texture

def test_resolve_existing_and_missing(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"x")
    assert resolve_texture("a.jpg", [tmp_path]) == tmp_path / "a.jpg"
    assert resolve_texture("nope.jpg", [tmp_path]) is None  # Review Focus 3
    assert resolve_texture(None, [tmp_path]) is None
```

```python
# tests/render/test_renderer_gl.py
import numpy as np, pytest
moderngl = pytest.importorskip("moderngl")
pytestmark = pytest.mark.gl

@pytest.fixture
def ctx():
    try:
        return moderngl.create_standalone_context(require=330)
    except Exception as exc:
        pytest.skip(f"no GL: {exc}")

def test_planet_is_drawn_in_center(ctx):
    from spacesim.core.scenario import load_scenario
    from spacesim.render.renderer import Renderer, RenderOptions
    from spacesim.render.camera import OrbitCamera
    w = load_scenario("scenarios/earth_moon.toml").simulation.world
    cam = OrbitCamera(target_id=w.find("Earth").id, distance=3e7)
    tex = Renderer(ctx).render(w, cam, 64, 64, RenderOptions(), None)
    px = np.frombuffer(tex.read(), dtype=np.uint8).reshape(64, 64, -1)
    assert px[32, 32, :3].sum() > 0          # clear colour is black

def test_zero_size_viewport_renders_nothing(ctx):  # Review Focus 2
    from spacesim.core.scenario import load_scenario
    from spacesim.render.renderer import Renderer, RenderOptions
    from spacesim.render.camera import OrbitCamera
    w = load_scenario("scenarios/earth_moon.toml").simulation.world
    assert Renderer(ctx).render(w, OrbitCamera(target_id=0), 0, 0, RenderOptions(), None) is None

def test_missing_texture_falls_back(ctx, tmp_path):  # Review Focus 3
    from spacesim.render.textures import TextureCache
    assert TextureCache(ctx, [tmp_path]).get("missing.jpg") is None
```

- [ ] **Step 2: Run** `pytest tests/render -v`. Expected: FAIL.
- [ ] **Step 3: Implement `textures.py`, the shaders and `renderer.py`, and wire `Renderer` into the Viewport window.** Log-depth vertex snippet:
  `gl_Position.z = (log2(max(1e-6, 1.0 + gl_Position.w)) * Fcoef - 1.0) * gl_Position.w;`
  The fragment shader writes `gl_FragDepth = log2(vFragW) * Fcoef * 0.5;`, where `vFragW = 1.0 + gl_Position.w` is passed down from the vertex shader.
- [ ] **Step 4: Run** `pytest -v`, then `spacesim` and `spacesim scenarios/solar_system.toml`. Expected: tests pass, Earth is textured and lit, and the Sun glows. Nothing z-fights when the camera targets Earth while the Sun is 1 AU away.
- [ ] **Step 5: Commit**: `git commit -m "feat(render): lit textured bodies with log depth and floating origin"`

---

### Task 5: Orbit lines and trails

**Files:**
- Create: `src/spacesim/render/trails.py`, `src/spacesim/render/shaders/line.vert`, `src/spacesim/render/shaders/line.frag`
- Modify: `src/spacesim/render/renderer.py`
- Test: `tests/render/test_trails.py`

**Interfaces:**
- Consumes: `hierarchy.osculating_elements`, `kepler.conic_points`, `World`
- Produces: `class Trails(capacity: int = 400)` with methods:
  - `record(world: World) -> None`: stores each body's position **relative to its `parent_id`** (absolute if it has no parent). A new sample is stored once `world.time` has advanced by at least the body's interval since its last sample. The interval is `period/capacity` for a closed osculating orbit around its primary, otherwise 600 s. Intervals are cached per body and recomputed when `parent_id` changes.
  - `points(body_id: int) -> np.ndarray (k,3) float64`: oldest first, relative to the parent.
  - `forget(body_id: int) -> None`
- Renderer draws:
  - Orbit lines: `conic_points` (256 points) around the osculating primary, offset by the primary's current position. The line takes the body's `color` at alpha 0.5, or full cyan if selected. Skipped for bodies with no primary.
  - Trails: drawn offset by the parent's current position, with alpha fading from 0 (oldest) to 0.8 (newest).
  - Both are controlled by `RenderOptions.show_orbits` and `show_trails`. Line vertices go through `to_render_space` and use log depth.

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
from spacesim.core.scenario import load_scenario
from spacesim.render.trails import Trails

def test_trail_is_relative_to_parent_and_bounded():
    sim = load_scenario("scenarios/earth_moon.toml").simulation; sim.time_warp = 1e4
    w = sim.world; t = Trails(capacity=10); iss = w.find("ISS").id; earth = w.find("Earth").id
    for _ in range(400):
        sim.advance(0.016); t.record(w)
    pts = t.points(iss)
    assert 2 <= len(pts) <= 10
    np.testing.assert_allclose(np.linalg.norm(pts, axis=1), 6.778e6, rtol=0.01)
    current = w.pos[w.index_of(iss)] - w.pos[w.index_of(earth)]
    assert np.linalg.norm(pts[-1] - current) < 2 * np.pi * 6.778e6 / 10 * 1.1  # within one sample interval

def test_forget():
    sim = load_scenario("scenarios/earth_moon.toml").simulation
    t = Trails(); t.record(sim.world); bid = sim.world.find("ISS").id
    t.forget(bid)
    assert len(t.points(bid)) == 0
```

- [ ] **Step 2: Run** `pytest tests/render/test_trails.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `Trails`, the line shader, and orbit/trail drawing in `Renderer`.**
- [ ] **Step 4: Run** `pytest -v` and `spacesim`. Expected: tests pass. The ISS orbit line is visible, and the Lunar Orbiter's orbit moves along with the Moon.
- [ ] **Step 5: Commit**: `git commit -m "feat(render): osculating orbit lines and parent-relative trails"`

---

### Task 6: App state, commands, panels and viewport interaction

**Files:**
- Create: `src/spacesim/app/state.py`, `src/spacesim/app/commands.py`, `src/spacesim/app/format.py`, `src/spacesim/app/panels.py`, `src/spacesim/app/viewport.py`
- Modify: `src/spacesim/app/main.py`
- Test: `tests/app/test_commands.py`, `tests/app/test_format.py`

**Interfaces:**
- Consumes: everything above.
- Produces (`state.py`): `@dataclass class AppState` with fields:
  - `scenario: Scenario`
  - `scenario_path: Path | None`
  - `camera: OrbitCamera`
  - `options: RenderOptions`
  - `trails: Trails`
  - `selected_id: int | None = None`
  - `status: str = ""`
  - `seen_events: int = 0`
- Produces (`commands.py`, no imgui imports):
  - `WARP_STEPS = (0.1, 1, 10, 100, 1e3, 1e4, 1e5, 1e6, 1e7)`
  - `warp_up(state) -> None` and `warp_down(state) -> None`: move to the next or previous step, clamped at the ends.
  - `select(state, body_id: int | None) -> None`
  - `focus(state, body_id: int) -> None`: sets `camera.target_id` and `camera.min_distance = 1.05*radius`. It also sets `distance` to `max(4*radius, min_distance)` when the current distance is outside `[min_distance, 1000*radius]`.
  - `remove_body(state, body_id: int) -> None`: calls `World.remove` and `trails.forget`, then `sync_after_world_change`.
  - `sync_after_world_change(state) -> None`, called every frame after `advance`:
    - If `selected_id` is gone, it clears it.
    - If `camera.target_id` is gone, it re-targets the old target's former parent (remember it via `state` before removal, or via the `CollisionEvent.absorber_id`). Failing that, it re-targets the heaviest body.
    - It posts a status line for each new event in `simulation.events[seen_events:]`.
- Produces (`format.py`):
  - `format_duration(seconds: float) -> str`: e.g. `"3 d 04:12:05"`, or `"12.5 yr"` once past 1000 days.
  - `format_distance(m: float) -> str`: `"950 m"`, `"384,400 km"`, or `"5.20 AU"` once ≥ 0.1 AU.
- Panels (`panels.py`, one function each, taking `state`):
  - **Bodies**: a tree by `parent_id`. Click selects, double-click focuses.
  - **Inspector**: name, kind, mass, radius, primary, osculating a / e / i / period / periapsis / apoapsis, plus a "Focus" button and a "Remove" button.
  - **Time**: pause toggle, warp buttons, current warp, `effective_warp`, a red "warp limited" label when `warp_limited`, and sim time via `format_duration`.
  - **Events**: a scrolling list of `CollisionEvent`s.
  - Status bar: `state.status`.
- Viewport (`viewport.py`):
  - Left-drag orbits.
  - The mouse wheel zooms.
  - A click with no drag (moved < 4 px) picks via `camera.screen_ray` + `ray_sphere_pick` over `renderer.last_draw`, then selects.
  - Double-click focuses.
  - Labels are body names drawn with the imgui window draw list at `project_to_screen` positions. They're hidden for bodies whose displayed size is under 2 px when more than 50 bodies are on screen.

- [ ] **Step 1: Write the failing tests**

```python
# tests/app/test_commands.py
from pathlib import Path
import pytest
from spacesim.core.scenario import load_scenario
from spacesim.render.camera import OrbitCamera
from spacesim.render.renderer import RenderOptions
from spacesim.render.trails import Trails
from spacesim.app.state import AppState
from spacesim.app import commands

@pytest.fixture
def state():
    sc = load_scenario("scenarios/earth_moon.toml")
    s = AppState(sc, Path("scenarios/earth_moon.toml"), OrbitCamera(), RenderOptions(), Trails())
    commands.focus(s, sc.simulation.world.find("Earth").id)
    return s

def w(s): return s.scenario.simulation.world

def test_focus_sets_min_distance(state):
    assert state.camera.min_distance == pytest.approx(1.05 * 6.371e6)

def test_removing_focused_and_selected_body_retargets_parent(state):  # Review Focus 1
    moon = w(state).find("Moon").id
    commands.focus(state, moon); commands.select(state, moon)
    commands.remove_body(state, moon)
    commands.sync_after_world_change(state)
    assert state.selected_id is None and state.camera.target_id == w(state).find("Earth").id

def test_absorbed_target_follows_absorber(state):  # Review Focus 1
    iss = w(state).find("ISS"); earth = w(state).find("Earth")
    commands.focus(state, iss.id)
    i = w(state).index_of(iss.id)
    w(state).pos[i] = w(state).pos[w(state).index_of(earth.id)] + [1e6, 0, 0]  # inside Earth, nonzero distance
    state.scenario.simulation.step(1.0)
    commands.sync_after_world_change(state)
    assert state.camera.target_id == earth.id and "ISS" in state.status

def test_warp_steps_clamp(state):
    for _ in range(20): commands.warp_up(state)
    assert state.scenario.simulation.time_warp == 1e7
    for _ in range(20): commands.warp_down(state)
    assert state.scenario.simulation.time_warp == 0.1
```

```python
# tests/app/test_format.py
from spacesim.app.format import format_duration, format_distance
from spacesim.core.units import AU, DAY

def test_formats():
    assert format_duration(3 * DAY + 4 * 3600 + 12 * 60 + 5) == "3 d 04:12:05"
    assert format_duration(12.5 * 365.25 * DAY) == "12.5 yr"
    assert format_distance(950) == "950 m"
    assert format_distance(3.844e8) == "384,400 km"
    assert format_distance(5.2 * AU) == "5.20 AU"
```

- [ ] **Step 2: Run** `pytest tests/app -v -m "not gl"`. Expected: FAIL.
- [ ] **Step 3: Implement `state.py`, `format.py` and `commands.py`** until the tests pass, then `panels.py` and `viewport.py`. The frame loop in `main.py` is: `advance(imgui.get_io().delta_time)` → `trails.record` → `sync_after_world_change` → panels.
- [ ] **Step 4: Run** `pytest -v`, then `spacesim scenarios/black_hole_flyby.toml` at 1e6 warp. Expected: tests pass. Clicking a planet selects it and the Inspector fills in. The black hole approaches, and collision events appear in Events and the status bar.
- [ ] **Step 5: Commit**: `git commit -m "feat(app): state, commands, panels, picking and labels"`

---

### Task 7: Add body, open/save, keyboard shortcuts

**Files:**
- Modify: `src/spacesim/app/commands.py`, `src/spacesim/app/panels.py`, `src/spacesim/app/main.py`
- Test: `tests/app/test_commands.py` (extend)

**Interfaces:**
- Produces (`commands.py`):
  - `add_body(state, body: Body, parent_id: int, el: OrbitalElements) -> int`: places the body relative to the parent's *current* state with `mu = G*(m_parent + m_body)`, selects it, and returns its id.
  - `apply_elements(state, body_id: int, el: OrbitalElements) -> None`: re-places an existing body the same way.
  - `open_scenario(state, path: Path) -> bool`: on success, replaces the scenario, resets trails, focuses the first star/planet, sets `scenario_path` and returns True. On `ScenarioError` or `OSError`, sets `status = f"Could not open {path.name}: {err}"`, leaves everything else unchanged and returns False.
  - `save_scenario_as(state, path: Path) -> None`: calls `core.scenario.save_scenario`, then sets `scenario_path` and `status`.
- UI:
  - A menu bar with File → Open… / Save / Save As… (via `imgui_bundle.portable_file_dialogs`) / Quit, and View → Orbits / Trails / Exaggerate sizes.
  - An "Add body" modal with name, kind, mass, radius, a parent combo, and a, e, i, RAAN, argp, ν. Inputs accept unit strings through `parse_quantity`, and a parse error is shown inline.
  - The Inspector gets an editable copy of the elements with an "Apply" button.
- Shortcuts, active when the Viewport is focused:
  - `Space` toggles pause.
  - `.` / `,` step the warp up / down.
  - `F` focuses the selection.
  - `Delete` removes the selection.
  - `Ctrl+S` saves.
  - `Ctrl+O` opens.

- [ ] **Step 1: Write the failing tests** (add to `tests/app/test_commands.py`)

```python
import numpy as np
from spacesim.core.bodies import Body
from spacesim.core.kepler import OrbitalElements

def test_add_body_around_moon(state):
    moon = w(state).find("Moon").id
    bid = commands.add_body(state, Body("Probe", "satellite", 10.0, 1.0, parent_id=moon),
                            moon, OrbitalElements.from_a(2.5e6, 0.0))
    d = w(state).pos[w(state).index_of(bid)] - w(state).pos[w(state).index_of(moon)]
    assert np.linalg.norm(d) == pytest.approx(2.5e6) and state.selected_id == bid

def test_open_broken_scenario_keeps_current(state, tmp_path):  # Review Focus 5
    bad = tmp_path / "bad.toml"; bad.write_text('name = "x"\n[[body]]\nname = "A"\n')
    before = state.scenario
    assert commands.open_scenario(state, bad) is False
    assert state.scenario is before and "bad.toml" in state.status

def test_save_then_open_round_trip(state, tmp_path):
    p = tmp_path / "s.toml"; commands.save_scenario_as(state, p)
    assert commands.open_scenario(state, p) is True and w(state).find("Lunar Orbiter") is not None
```

- [ ] **Step 2: Run** `pytest tests/app/test_commands.py -v`. Expected: the 3 new tests FAIL.
- [ ] **Step 3: Implement the commands, then the menu, modal, editable inspector and shortcuts.**
- [ ] **Step 4: Run** `pytest -v` and check by hand: add a satellite around the Lunar Orbiter's parent, save, reopen, then try to open a non-TOML file. Expected: tests pass, the round trip keeps the new satellite, and the broken file shows a status message.
- [ ] **Step 5: Commit**: `git commit -m "feat(app): add body, scenario open/save, shortcuts"`

---

### Task 8: Retire legacy and finish onboarding docs

**Files:**
- Delete: `legacy/` (after confirming with the project owner about the two personal images; keep either one in `assets/textures/` under a descriptive name if it's wanted)
- Modify: `README.md` (add a screenshot, a controls table, and a "make your own scenario" section), `pyproject.toml` (no change unless skyfield goes back for `[tle]`)
- Create: `docs/screenshot.png`, `CONTRIBUTING.md` (one page: setup, `pytest -m "not gl"` vs full `pytest`, the architecture rule "core never imports render/app", how to add a body kind)

- [ ] **Step 1: Parity check against v1**, ticking each off by hand in `spacesim`: textured planet; multiple satellites; a satellite of a satellite (Lunar Orbiter); camera orbit and zoom; play/pause and speed keys; configure a satellite (Inspector Apply); remove a satellite; save/load. Anything missing becomes a task before going further.
- [ ] **Step 2: Delete `legacy/`** with `git rm -r legacy` after the owner confirms.
- [ ] **Step 3: Write the README, CONTRIBUTING and screenshot.**
- [ ] **Step 4: Verify**: `pip install -e ".[dev]"` in a fresh venv, then `pytest -v && ruff check . && spacesim`. Expected: all green and the app launches.
- [ ] **Step 5: Commit**: `git commit -m "chore: retire v1, onboarding docs"`
