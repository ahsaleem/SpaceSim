# Phase 3A: Friendly Controls Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Bring back v1's friendlier controls, improved: a bounded orbit editor with a draggable 2D preview, free Add body with per-kind defaults, a Bodies menu, a Focus dropdown, a time toolbar and Simulation menu, New simulation with unsaved-changes prompts, and Lighting & display controls.

**Architecture:** Pure state objects in `app/` (`OrbitDraft`, `session.py`, preview geometry) carry all logic and are unit-tested without imgui; thin imgui widgets draw them. Core gains only a subtree shift and three optional scenario keys. The renderer gains a dashed "ghost" orbit and a configurable light model chosen by a pure `render/lighting.py`.

**Tech Stack:** Python ≥ 3.11, NumPy, imgui-bundle 1.93.101 (hello_imgui), ModernGL 5.13 (GL 3.3 core), tomllib/tomli-w, pytest, ruff.

**Spec:** `docs/superpowers/specs/2026-12-16-phase3-controls-and-spaceflight-design.md` (Part A, §6, plus §9 items 1, 2, 6, 7, 9). Parent spec: `docs/superpowers/specs/2026-12-16-spacesim-v2-design.md`. Part B (spaceflight) gets its own plan after this one merges.

## Global Constraints

- `core` never imports `render` or `app`; `render` never imports `imgui_bundle`; app logic lives in pure functions over `AppState` (no imgui) — widgets only draw and forward.
- After any hand edit of `world.pos`/`world.vel` or `Body` fields, call `world.invalidate()`.
- SI units internally (m, kg, s, rad, float64); units appear only in the UI and scenario files. Typed fields use `spacesim.core.units.parse_quantity`.
- No new runtime dependencies in Phase 3A.
- Scenario files stay backward compatible: every new key is optional; `dumps_scenario` → `loads_scenario` round-trips every new key.
- Every slider/handle also has a typed field that accepts units ("400 km", "0.3 AU", "28.5 deg").
- Tests: `pytest -m "not gl"` must pass without a GPU; GL tests carry `@pytest.mark.gl`. `ruff check .` clean.
- GUI runs during development: `spacesim --frames N` with N ≤ 300 only; never click or move the mouse; prefer offscreen readback.
- Line endings LF (`.gitattributes`); commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. Typed garbage, a bare number, a negative or out-of-range value in any orbit field → clamped or refused with a readable message on that field; never an exception, never an orbit inside the parent. (Test: Task 3.)
2. The body being edited — or its parent — is removed or absorbed while the Add/Edit editor is open → the editor closes or drops the draft on the next frame instead of raising `KeyError`. (Test: Task 3.)
3. Reset to start on a scenario that was never saved (New ▸ Empty) or whose file was deleted since opening → restores from the in-memory snapshot, not the file. (Test: Task 2.)
4. An empty world (New ▸ Empty): Focus dropdown, Bodies menu, lighting with no stars, and Add body (only "None (place freely)" available) all work. (Tests: Tasks 6, 8, 9.)
5. A scenario with ~1,000 satellites → the Bodies menu groups any parent's children beyond 50 into "N more…" sub-menus of 50, so menus stay usable. (Test: Task 9.)

---

### Task 1: Core — move a body with its family, new scenario keys

**Files:**
- Modify: `src/spacesim/core/world.py`, `src/spacesim/core/bodies.py`, `src/spacesim/core/scenario.py`, `scenarios/solar_system.toml`
- Test: `tests/core/test_world.py`, `tests/core/test_scenario.py`

**Interfaces:**
- Produces: `World.descendants(body_id: int) -> list[int]` (ids, depth-first, excluding `body_id`); `World.shift_family(body_id: int, dr: np.ndarray, dv: np.ndarray) -> None` (adds dr/dv to the body and all descendants, then `invalidate()`); `Body.emits_light: bool = False`; `Scenario.epoch: datetime | None = None` (timezone-aware UTC); `Scenario.frame: Literal["equatorial", "ecliptic"] = "equatorial"`. Scenario keys: top-level `epoch` (ISO-8601 string), `frame`; body key `emits_light` (bool).

- [ ] **Step 1: Write the failing tests**

```python
def test_shift_family_moves_descendants_and_keeps_relative_state(sun_earth_moon_iss):
    w = sun_earth_moon_iss
    earth, moon, iss = (w.find(n).id for n in ("Earth", "Moon", "ISS"))
    rel = w.pos[w.index_of(moon)] - w.pos[w.index_of(earth)]
    w.shift_family(earth, np.array([1e9, 0, 0]), np.array([0, 10.0, 0]))
    assert np.allclose(w.pos[w.index_of(moon)] - w.pos[w.index_of(earth)], rel)
    assert sorted(w.descendants(earth)) == sorted([moon, iss])
    assert w.pos[w.index_of(w.find("Sun").id)].tolist() == [0, 0, 0]

def test_scenario_round_trips_epoch_frame_and_emits_light():
    text = '''name = "x"
epoch = "2000-01-01T12:00:00Z"
frame = "ecliptic"
[[body]]
name = "Lamp"
kind = "planet"
mass = "1 kg"
emits_light = true
state = { pos = [0,0,0], vel = [0,0,0] }
'''
    sc = loads_scenario(text)
    again = loads_scenario(dumps_scenario(sc))
    assert again.epoch == datetime(2000, 1, 1, 12, tzinfo=UTC)
    assert again.frame == "ecliptic"
    assert again.simulation.world.find("Lamp").emits_light is True

def test_scenario_rejects_bad_epoch_and_frame():
    for bad in ('epoch = "yesterday"', 'frame = "galactic"', "epoch = 5"):
        with pytest.raises(ScenarioError):
            loads_scenario(f'name = "x"\n{bad}\n')

def test_old_scenarios_default_to_no_epoch_equatorial():
    sc = load_scenario(SCENARIO_DIR / "earth_moon.toml")
    assert sc.epoch is None and sc.frame == "equatorial"
```

- [ ] **Step 2: Run them to verify they fail**

Run: `pytest tests/core/test_world.py tests/core/test_scenario.py -v`
Expected: FAIL (`AttributeError: 'World' object has no attribute 'shift_family'`, unknown key `epoch`).

- [ ] **Step 3: Implement** the interfaces above. `epoch` is parsed with `datetime.fromisoformat` (accept a trailing `Z`), naive times are rejected; `dumps_scenario` writes `epoch` as `YYYY-MM-DDTHH:MM:SSZ` only when set, `frame` only when `"ecliptic"`, `emits_light` only when true. Add `epoch = "2000-01-01T12:00:00Z"` and `frame = "ecliptic"` to `scenarios/solar_system.toml`.

- [ ] **Step 4: Run all core tests**

Run: `pytest tests/core -q`
Expected: all pass.

- [ ] **Step 5: Commit** — `feat(core): shift_family, scenario epoch/frame/emits_light`

---

### Task 2: Session — dirty flag, snapshot, Reset to start, New, save guard

**Files:**
- Create: `src/spacesim/app/session.py`
- Modify: `src/spacesim/app/state.py`, `src/spacesim/app/commands.py`, `src/spacesim/app/dialogs.py`
- Test: `tests/app/test_session.py`, `tests/app/test_commands.py`

**Interfaces:**
- Consumes: Task 1 scenario keys.
- Produces (in `session.py`):
  - `AppState` (in `state.py`, so `commands` can use them without importing `session`) gains `dirty: bool = False`, `snapshot: str = ""` (scenario TOML text) and methods `take_snapshot() -> None` (`snapshot = dumps_scenario(scenario)`, `dirty = False`) and `mark_dirty() -> None`. `session.py` may import `commands`; `commands` never imports `session`.
  - `reset_to_start(state) -> None` — rebuild the scenario from `state.snapshot` (never the file), keep `time_warp`, camera distance/angles; keep `camera.target_id`/`selected_id` only if a body of the same name exists in the restored world (ids restart), else `focus_default`; fresh `Trails`; `dirty = False`.
  - `is_bundled(path: Path | None) -> bool` — True for paths inside `paths.SCENARIO_DIR`.
  - `unique_name(world: World, base: str) -> str` — `base`, else `"base 2"`, `"base 3"`, …
  - `class Template(StrEnum): EMPTY="empty"; SINGLE_PLANET="single_planet"; EARTH_MOON="earth_moon"; SOLAR_SYSTEM="solar_system"`.
  - `@dataclass CentralBody: name="Earth", mass=M_EARTH, radius=6.371e6, rotation_period=86164.1, texture: str | None = "earth_day.jpg"`.
  - `new_simulation(state, template: Template, name: str, central: CentralBody | None = None) -> None` — EARTH_MOON/SOLAR_SYSTEM load the bundled files; SINGLE_PLANET builds one planet at the origin from `central`; EMPTY builds an empty world. Sets `scenario_path = None`, takes a snapshot, `focus_default`.
  - `open_scenario` (existing command) and `save_scenario_as` now call `state.take_snapshot()`; `add_body`, `remove_body`, `apply_elements` call `state.mark_dirty()`.
  - `dialogs.save(state)` acts as Save As when `scenario_path is None or is_bundled(scenario_path)`.

- [ ] **Step 1: Write the failing tests**

```python
def test_reset_restores_snapshot_not_file(tmp_path):  # Review Focus 3
    s = _state_from(tmp_path / "x.toml")          # helper: writes earth_moon copy, opens it
    (tmp_path / "x.toml").unlink()
    t0 = s.scenario.simulation.world.time
    s.scenario.simulation.advance(0.1); commands.remove_body(s, _id(s, "Moon"))
    assert s.dirty
    session.reset_to_start(s)
    assert s.scenario.simulation.world.find("Moon") is not None
    assert s.scenario.simulation.world.time == t0 and not s.dirty

def test_reset_on_unsaved_new_empty_simulation():  # Review Focus 3
    s = _state()
    session.new_simulation(s, session.Template.EMPTY, "Blank")
    session.reset_to_start(s)
    assert len(s.scenario.simulation.world) == 0 and s.camera.target_id is None

def test_reset_keeps_focus_by_name_and_warp():
    s = _state(); commands.focus(s, _id(s, "Moon")); s.scenario.simulation.time_warp = 1e4
    session.reset_to_start(s)
    assert s.camera.target_id == _id(s, "Moon") and s.scenario.simulation.time_warp == 1e4

def test_save_takes_snapshot_and_clears_dirty(tmp_path): ...
def test_is_bundled():
    assert session.is_bundled(SCENARIO_DIR / "earth_moon.toml")
    assert not session.is_bundled(Path("elsewhere/earth_moon.toml"))
def test_unique_name():  # "Satellite" taken -> "Satellite 2"; both taken -> "Satellite 3"
def test_new_single_planet_uses_central_body():
    s = _state()
    session.new_simulation(s, session.Template.SINGLE_PLANET, "Mars only",
                           session.CentralBody("Mars", 6.417e23, 3.3895e6, 88642.0, None))
    (b,) = s.scenario.simulation.world.bodies
    assert (b.name, b.mass, b.kind) == ("Mars", 6.417e23, BodyKind.PLANET)
    assert s.scenario_path is None and not s.dirty
```

- [ ] **Step 2: Run to verify failure** — `pytest tests/app/test_session.py -v` → FAIL (`ModuleNotFoundError: spacesim.app.session`).
- [ ] **Step 3: Implement** the interfaces above.
- [ ] **Step 4: Run** `pytest tests/app -q` → all pass.
- [ ] **Step 5: Commit** — `feat(app): session snapshot, dirty flag, reset, new simulation`

---

### Task 3: OrbitDraft — the orbit editor's state

**Files:**
- Create: `src/spacesim/app/orbit_draft.py`
- Test: `tests/app/test_orbit_draft.py`

**Interfaces:**
- Consumes: `OrbitalElements`, `soi_radius`, `schwarzschild_radius`, `parse_quantity`.
- Produces:
  - `@dataclass OrbitDraft`: `parent_id: int`, `body_id: int | None` (None while adding), `mu: float`, `parent_radius: float`, `soi: float`, `a: float`, `e: float`, `i: float`, `raan: float`, `argp: float`, `nu: float`, `error: str = ""`.
  - `OrbitDraft.for_parent(world, parent_id, body_mass, el: OrbitalElements | None = None, body_id=None) -> OrbitDraft` — `mu = G·(M_parent + m)`; `parent_radius` is `3 × r_s` for a black hole, else the radius; `soi = soi_radius(world, parent_id)`.
  - `min_a() -> float` = `parent_radius / (1 − e)`; `max_e() -> float` = `min(MAX_E, 1 − parent_radius / a)`, `MAX_E = 0.99`.
  - `set_a(a)`, `set_e(e)`, `set_angle(name, value)` (wraps raan/argp/nu to [0, 2π), clamps i to [0, π]) — each clamps and returns `bool` "was clamped".
  - `set_periapsis(r)` (keeps apoapsis), `set_apoapsis(r)` (keeps periapsis) — clamp to the surface and to `e ≤ MAX_E`.
  - `set_field_text(name: str, text: str) -> None` — parses with units (`a`: default "km"; angles: default "deg"; `e`: plain number); on parse failure sets `error = "<Label>: <reason>"` and leaves the value; on success clears `error`, clamps, and on clamping sets `error = "<Label> limited to <value>"`.
  - Readouts: `periapsis_altitude`, `apoapsis_altitude`, `period`, `speed_at_periapsis`, `speed_at_apoapsis` (vis-viva), `escapes: bool` (apoapsis > soi).
  - `elements() -> OrbitalElements` (via `from_a`).
  - `is_valid_in(world) -> bool` — parent (and `body_id` if set) still exist and the parent is massive.

- [ ] **Step 1: Write the failing tests** (Earth: R = 6.371e6, μ = G·M_EARTH)

```python
def test_e_change_raises_min_a_and_a_change_lowers_max_e(earth_draft):
    d = earth_draft; d.set_a(7.0e6)
    assert d.max_e() == pytest.approx(1 - 6.371e6 / 7.0e6)
    assert d.set_e(0.5) is True and d.e == pytest.approx(d.max_e())
    d.set_e(0.2); assert d.min_a() == pytest.approx(6.371e6 / 0.8)

def test_set_apoapsis_keeps_periapsis(earth_draft):
    d = earth_draft; d.set_a(7.0e6); d.set_e(0.0)
    d.set_apoapsis(4.2164e7)
    assert d.elements().periapsis == pytest.approx(7.0e6)
    assert d.elements().apoapsis == pytest.approx(4.2164e7)

def test_periapsis_cannot_go_below_surface(earth_draft):
    earth_draft.set_periapsis(1.0); assert earth_draft.elements().periapsis >= 6.371e6

@pytest.mark.parametrize("text", ["banana", "", "-5 km", "1e400", "12 parsecs"])
def test_bad_text_never_raises_and_never_goes_inside_parent(earth_draft, text):  # Review Focus 1
    earth_draft.set_field_text("a", text)
    assert earth_draft.error and earth_draft.elements().periapsis >= 6.371e6

def test_units_accepted(earth_draft):
    earth_draft.set_field_text("a", "42164 km"); assert earth_draft.a == pytest.approx(4.2164e7)
    earth_draft.set_field_text("i", "28.5"); assert earth_draft.i == pytest.approx(math.radians(28.5))

def test_angles_wrap_and_inclination_clamps(earth_draft):
    earth_draft.set_angle("raan", math.radians(370)); assert earth_draft.raan == pytest.approx(math.radians(10))
    assert earth_draft.set_angle("i", math.radians(200)) is True and earth_draft.i == pytest.approx(math.pi)

def test_readouts_geo(earth_draft):
    earth_draft.set_a(4.2164e7); earth_draft.set_e(0.0)
    assert earth_draft.period == pytest.approx(86164, rel=1e-3)
    assert earth_draft.periapsis_altitude == pytest.approx(4.2164e7 - 6.371e6)

def test_escape_warning(sun_earth_moon_iss): # moon-parent draft with apoapsis beyond Moon's SOI -> escapes

def test_black_hole_minimum_is_three_schwarzschild_radii():

def test_draft_invalid_after_parent_or_body_removed(sun_earth_moon_iss):  # Review Focus 2
    w = sun_earth_moon_iss
    d = OrbitDraft.for_parent(w, w.find("Moon").id, 1000.0)
    w.remove(w.find("Moon").id)
    assert d.is_valid_in(w) is False
```

- [ ] **Step 2: Run** `pytest tests/app/test_orbit_draft.py -v` → FAIL (module missing).
- [ ] **Step 3: Implement** the interfaces above.
- [ ] **Step 4: Run** `pytest tests/app -q` → all pass.
- [ ] **Step 5: Commit** — `feat(app): OrbitDraft with coupled limits and readouts`

---

### Task 4: Orbit preview geometry and the orbit editor widget

**Files:**
- Create: `src/spacesim/app/orbit_preview.py` (pure), `src/spacesim/app/widgets.py` (imgui)
- Test: `tests/app/test_orbit_preview.py`

**Interfaces:**
- Consumes: `OrbitDraft` (Task 3).
- Produces (`orbit_preview.py`, canvas coordinates in px, origin top-left, periapsis to the **left** of the focus like v1):
  - `@dataclass PreviewView: width: float, height: float, zoom: float = 1.0` with `scale(draft) -> float` (px per metre, fits the apoapsis-to-periapsis span to 90 % of the width at zoom 1) and `focus_px(draft) -> tuple[float, float]`.
  - `ellipse_px(draft, view, n=128) -> np.ndarray` (n×2), `periapsis_px`, `apoapsis_px`, `body_px` (at ν), `parent_radius_px` (≥ 3 px).
  - `class Handle(StrEnum): PERIAPSIS, APOAPSIS, BODY, NONE`; `hit_handle(draft, view, x, y, tol=8.0) -> Handle`.
  - `drag(draft, view, handle, x, y) -> None` — PERIAPSIS/APOAPSIS: distance from focus along the apse line → `set_periapsis`/`set_apoapsis`; BODY: angle from focus → ν; NONE (click on empty canvas): `set_e(clamped distance-from-focus / half-width)` as in v1.
- Produces (`widgets.py`): `orbit_editor(draft: OrbitDraft, view: PreviewView, key: str) -> bool` — draws six typed fields (label, `input_text` committed on Enter/deactivate → `set_field_text`) each with `-`/`+` buttons (a: ×0.9/×1.1; e: ∓0.01; angles: ∓1°), the readouts (via `format_distance`/`format_duration`; km/s for speeds), an escape warning, `draft.error` in `ERROR_COLOR`, and a canvas (`invisible_button` + window draw list) with the parent disc, ellipse, apse line, markers; mouse drag on the canvas calls `hit_handle`/`drag`; wheel zooms `view.zoom` (0.2–20). Returns True when the draft changed this frame.

- [ ] **Step 1: Write the failing tests**

```python
def test_periapsis_left_apoapsis_right_of_focus(ellipse_draft, view):
    fx, _ = focus_px(ellipse_draft, view)
    assert periapsis_px(ellipse_draft, view)[0] < fx < apoapsis_px(ellipse_draft, view)[0]

def test_hit_handles(ellipse_draft, view):
    assert hit_handle(ellipse_draft, view, *apoapsis_px(ellipse_draft, view)) is Handle.APOAPSIS
    assert hit_handle(ellipse_draft, view, 1, 1) is Handle.NONE

def test_drag_apoapsis_outward_keeps_periapsis(ellipse_draft, view):
    rp = ellipse_draft.elements().periapsis
    ax, ay = apoapsis_px(ellipse_draft, view)
    drag(ellipse_draft, view, Handle.APOAPSIS, ax + 20, ay)
    assert ellipse_draft.elements().periapsis == pytest.approx(rp)
    assert ellipse_draft.elements().apoapsis > rp

def test_drag_body_sets_true_anomaly(ellipse_draft, view):  # drag to straight above the focus -> nu = 90° or 270° (y down)
def test_click_empty_canvas_sets_eccentricity_within_limits(ellipse_draft, view):
def test_tiny_parent_still_drawn_at_least_3px(ellipse_draft, view):
```

- [ ] **Step 2: Run** `pytest tests/app/test_orbit_preview.py -v` → FAIL (module missing).
- [ ] **Step 3: Implement** `orbit_preview.py`, then `widgets.orbit_editor`.
- [ ] **Step 4: Run** `pytest -q -m "not gl"` → all pass; `spacesim --frames 60` exits 0 (the widget isn't wired in yet; this checks imports).
- [ ] **Step 5: Commit** — `feat(app): orbit preview geometry and orbit editor widget`

---

### Task 5: Renderer — dashed ghost orbit

**Files:**
- Modify: `src/spacesim/render/renderer.py`, `src/spacesim/app/state.py`, `src/spacesim/app/viewport.py`
- Test: `tests/render/test_renderer_gl.py`, `tests/render/test_ghost.py`

**Interfaces:**
- Consumes: `conic_points`, `OrbitalElements`.
- Produces: `render/renderer.py`: `@dataclass Ghost: parent_id: int, elements: OrbitalElements`; `GHOST_COLOR = (1.0, 0.85, 0.2, 0.9)`; pure `dash(points: np.ndarray, closed: bool) -> np.ndarray` returning segment endpoint pairs for every other segment (for `moderngl.LINES`); `Renderer.render(..., trails=None, ghost: Ghost | None = None)` draws the ghost around the parent's current position (skipped if the parent id is gone). `AppState.ghost: Ghost | None = None`; the viewport passes it through.

- [ ] **Step 1: Write the failing tests**

```python
def test_dash_keeps_every_other_segment():
    pts = np.arange(10 * 3, dtype=float).reshape(10, 3)
    pairs = dash(pts, closed=True)
    assert len(pairs) == 10 and np.array_equal(pairs[0], pts[0]) and np.array_equal(pairs[2], pts[2])

@pytest.mark.gl
def test_ghost_draws_and_missing_parent_is_skipped(ctx, sun_earth_moon_iss): # renders with Ghost(earth,...) and Ghost(9999,...) without error; pixel count of GHOST_COLOR > 0 in first case
```

- [ ] **Step 2: Run** → FAIL (`ImportError: dash`).
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `pytest -q` → all pass.
- [ ] **Step 5: Commit** — `feat(render): dashed ghost orbit`

---

### Task 6: Lighting model

**Files:**
- Create: `src/spacesim/render/lighting.py`
- Modify: `src/spacesim/render/renderer.py`, `src/spacesim/render/shaders/body.frag`
- Test: `tests/render/test_lighting.py`, `tests/render/test_renderer_gl.py`

**Interfaces:**
- Produces:
  - `RenderOptions` gains `light_intensity: float = 1.0` (0.3–5.0), `light_color: tuple[float, float, float] = (1, 1, 1)`, `ambient: float = 0.04` (0–0.5), `light_mode: LightMode = LightMode.STARS`, `fixed_direction: tuple[float, float, float] = (1, 0, 0)`, `show_labels: bool = True`, `trail_length: int = 400`.
  - `class LightMode(StrEnum): STARS="stars", HEADLIGHT="headlight", FIXED="fixed"`.
  - `COLOR_TEMPERATURES = {"2000 K": (1.0, 0.6, 0.3), "3000 K": (1.0, 0.85, 0.6), "5500 K": (1.0, 1.0, 1.0), "7000 K": (0.7, 0.8, 1.0)}` (v1 values).
  - `@dataclass Light: position: np.ndarray | None` (world space; None = directional) `, direction: np.ndarray | None, color: np.ndarray`.
  - `select_lights(world, target_pos: np.ndarray, camera_dir: np.ndarray, options) -> list[Light]` — STARS: emitters are stars plus `emits_light` bodies; the `MAX_LIGHTS = 4` with the largest `mass / |pos − target_pos|²` (tie-break by row); each light's colour = body colour × `light_color` × `light_intensity`; no emitters → one directional light from +x. HEADLIGHT: one directional light along `-camera_dir`. FIXED: one directional light along `fixed_direction`.
  - Shader: `uniform vec3 u_light_colors[4]` multiplies each light's diffuse; `u_ambient` from options. `emits_light` bodies render emissive (mode 1) like stars and get a glow.

- [ ] **Step 1: Write the failing tests**

```python
def test_five_stars_pick_four_strongest_by_mass_over_distance_squared(): ...
def test_emits_light_planet_is_a_light(sun_earth_moon_iss): ...
def test_no_emitters_gives_directional_from_x():  # Review Focus 4 (empty world too)
    assert select_lights(World(), np.zeros(3), np.array([0, 0, -1.0]), RenderOptions())[0].direction.tolist() == [1, 0, 0]
def test_headlight_follows_camera(): ...
def test_colour_is_body_times_global_times_intensity(): ...
@pytest.mark.gl
def test_intensity_brightens_lit_planet(ctx): # centre pixel brighter at intensity 3.0 than 0.5
```

- [ ] **Step 2: Run** → FAIL (module missing).
- [ ] **Step 3: Implement** `lighting.py`, replace `_upload_lights` with it, update the shader.
- [ ] **Step 4: Run** `pytest -q` → all pass.
- [ ] **Step 5: Commit** — `feat(render): configurable lighting (intensity, colour, ambient, modes, emitters)`

---

### Task 7: Add body dialog

**Files:**
- Create: `src/spacesim/app/add_body.py` (pure defaults + draft), `src/spacesim/app/add_body_dialog.py` (imgui)
- Modify: `src/spacesim/app/commands.py`, `src/spacesim/app/panels.py` (remove the old Add modal), `src/spacesim/app/main.py`
- Test: `tests/app/test_add_body.py`

**Interfaces:**
- Consumes: `OrbitDraft`, `orbit_editor`, `Ghost`, `session.unique_name`, `AppState.mark_dirty`.
- Produces:
  - `KIND_DEFAULTS: dict[BodyKind, KindDefaults]` with `KindDefaults(mass, radius, color)`: PLANET (M_EARTH, 6.371e6), MOON (M_MOON, 1.7374e6), SATELLITE (1000 kg, 5 m), ASTEROID (1e15 kg, 5 km), STAR (M_SUN, 6.957e8), BLACK_HOLE (10 M_SUN, 0 → Schwarzschild).
  - `default_parent(world, kind, selected_id) -> int | None` — PLANET/ASTEROID: heaviest star; MOON: selected planet, else first planet; SATELLITE: selected massive body, else first planet; STAR/BLACK_HOLE: None. Falls back to any massive body, else None.
  - `default_orbit(world, parent_id, kind) -> OrbitalElements` — circular; PLANET/MOON: a = 1.5 × the largest apoapsis among the parent's current children (osculating, relative to the parent), else 1 AU (PLANET) / 30 parent radii (MOON); SATELLITE: a = parent radius + 400 km; ASTEROID: 2.7 AU.
  - `MASS_UNITS = {"kg": 1, "Earth masses": M_EARTH, "Moon masses": M_MOON, "Sun masses": M_SUN}`, `RADIUS_UNITS = {"m": 1, "km": 1e3, "Earth radii": 6.371e6, "Sun radii": 6.957e8}`.
  - `@dataclass AddBodyDraft` (name, kind, mass, radius, color, texture, rotation_period, parent_id: int | None, orbit: OrbitDraft | None, free_pos: np.ndarray, free_vel: np.ndarray) with `AddBodyDraft.new(state, kind) -> AddBodyDraft` and `set_kind(state, kind)` (re-fills defaults, unique name, parent and orbit).
  - `commands.add_body_free(state, body, pos_rel, vel_rel) -> int` — places relative to the camera target's current state (or the origin with no target); selects it; marks dirty.
  - `add_body_dialog.request_open(state)` and `add_body_dialog.draw(state)` (modal "Add body"): Kind combo, Name, Mass and Radius (number + unit combo), Parent combo (massive bodies + "None (place freely)"), the orbit editor or free position (km/AU) and velocity (km/s) fields, Appearance (colour picker, texture combo of `TEXTURE_DIR` files + "Browse…" via `portable_file_dialogs` with a 64-px thumbnail, day length), Add / Cancel. While open, `state.ghost` shows the draft orbit; cleared on close. The camera does not move.

- [ ] **Step 1: Write the failing tests**

```python
def test_planet_defaults_go_around_the_sun_outside_existing_children(sun_earth_moon_iss): ...
def test_moon_defaults_to_selected_planet(sun_earth_moon_iss): ...
def test_satellite_defaults_to_400km(sun_earth_moon_iss): ...
def test_star_and_black_hole_have_no_parent(sun_earth_moon_iss): ...
def test_switching_kind_refills_defaults_and_names_uniquely(sun_earth_moon_iss): # "Planet", then "Planet 2" after one is added
def test_empty_world_only_free_placement():  # Review Focus 4
    s = _empty_state(); d = AddBodyDraft.new(s, BodyKind.PLANET)
    assert d.parent_id is None and d.orbit is None
def test_add_body_free_places_relative_to_camera_target(sun_earth_moon_iss): ...
def test_add_marks_dirty_and_selects_without_moving_camera(sun_earth_moon_iss): ...
```

- [ ] **Step 2: Run** → FAIL. - [ ] **Step 3: Implement**; delete the old `add_body_modal`, `_add`, `_build_body`, `default_parent` from `panels.py` and their tests that no longer apply. - [ ] **Step 4: Run** `pytest -q -m "not gl"`; `spacesim --frames 120` exits 0. - [ ] **Step 5: Commit** — `feat(app): Add body dialog with kind presets, free placement, orbit editor`

---

### Task 8: Inspector rework

**Files:**
- Modify: `src/spacesim/app/panels.py`, `src/spacesim/app/commands.py`
- Test: `tests/app/test_commands.py`, `tests/app/test_panels.py`

**Interfaces:**
- Consumes: `OrbitDraft`, `orbit_editor`, `Ghost`, `World.shift_family`, `AppState.mark_dirty`.
- Produces:
  - `commands.apply_elements(state, body_id, el)` now moves the body **with its family** (`shift_family` by the change in the body's state) and calls `state.trails.forget` for the body (Phase 2 minor M4).
  - `commands.set_appearance(state, body_id, *, color=None, texture=None, rotation_period=None, emits_light=None) -> None` — marks dirty, `invalidate()`.
  - `AppState.edit: OrbitDraft | None = None` (replaces the Phase 2 `_edit` module dict and `buffer_is_stale`), `commands.begin_edit(state, body_id) -> None`, `commands.end_edit(state) -> None`; `commands.sync_after_world_change` ends the edit when `edit.is_valid_in(world)` is False (Review Focus 2).
  - Inspector layout: Overview (kind, parent, mass, radius, distance and speed relative to parent in friendly units — no raw metres), Orbit (read-only osculating readout in km/AU, deg, period; "Edit orbit" button → `begin_edit`; while editing: the orbit editor, Apply / Cancel; `state.ghost` shows the draft; hyperbolic bodies: read-only with the note "Open orbit — edit by burns or scenario file"), Appearance (colour, texture combo + Browse, day length, Emits light), buttons Focus / Remove….

- [ ] **Step 1: Write the failing tests**

```python
def test_apply_moves_moons_with_planet(state):
    earth = _id(state, "Earth"); moon = _id(state, "Moon")
    rel = _rel(state, moon, earth)
    commands.apply_elements(state, earth, OrbitalElements.from_a(1.2 * AU, 0.1))
    assert np.allclose(_rel(state, moon, earth), rel)
def test_apply_clears_trail(state): ...
def test_edit_ends_when_body_absorbed(state):  # Review Focus 2
    commands.begin_edit(state, _id(state, "Moon")); state.scenario.simulation.world.remove(_id(state, "Moon"))
    commands.sync_after_world_change(state); assert state.edit is None and state.ghost is None
def test_set_appearance_marks_dirty(state): ...
```

- [ ] **Step 2: Run** → FAIL. - [ ] **Step 3: Implement.** - [ ] **Step 4: Run** `pytest -q -m "not gl"`; `spacesim --frames 120` exits 0. - [ ] **Step 5: Commit** — `feat(app): friendlier Inspector, family-preserving orbit edits`

---

### Task 9: Bodies menu, tree context menu, Remove confirmation, Focus dropdown

**Files:**
- Create: `src/spacesim/app/hierarchy_view.py` (pure)
- Modify: `src/spacesim/app/panels.py`, `src/spacesim/app/viewport.py`
- Test: `tests/app/test_hierarchy_view.py`

**Interfaces:**
- Produces:
  - `MENU_GROUP = 50`; `@dataclass Node: body_id: int, name: str, children: list["Node"]`; `tree(world) -> list[Node]` (roots by row order; bodies whose parent is missing are roots).
  - `chunk_children(children: list[Node]) -> list[tuple[str, list[Node]]]` — ≤ 50 children: one unnamed group; more: groups of 50 labelled `"<first name> … <last name>"` (Review Focus 5).
  - `remove_message(world, body_id) -> str` — e.g. `"Remove Earth? Moon and 1 satellite will orbit Sun instead."`; no children: `"Remove ISS?"`; children of a root: "…will drift freely".
  - `focus_choices(world) -> list[tuple[int, str]]` — depth-first, names indented two spaces per level.
  - Menu bar **Bodies** (replaces the Phase 2 Edit menu): nested menus from `tree`/`chunk_children`; each body: Focus, Edit… (`select` + `begin_edit`), Remove…; separator; Add body… (Ctrl+A). Bodies-panel rows get the same items in a right-click context menu, plus "Add body here…" (opens Add body with that parent).
  - Remove… opens a confirmation modal showing `remove_message`, Remove / Cancel. The Delete key opens the same modal.
  - Viewport: a "Focus:" combo at the top-left over the image (`focus_choices`, with a filter text box), shows "(nothing)" for an empty world; **Home** key → `focus_default`.

- [ ] **Step 1: Write the failing tests**

```python
def test_tree_nests_by_parent(sun_earth_moon_iss): ...
def test_thousand_children_chunked_by_fifty():  # Review Focus 5
    groups = chunk_children([Node(i, f"S{i:04d}", []) for i in range(1000)])
    assert len(groups) == 20 and all(len(g) == 50 for _, g in groups) and groups[0][0] == "S0000 … S0049"
def test_remove_message_names_children_and_new_parent(sun_earth_moon_iss):
    assert remove_message(sun_earth_moon_iss, sun_earth_moon_iss.find("Earth").id) == \
        "Remove Earth? Moon and 1 satellite will orbit Sun instead."
def test_focus_choices_empty_world():  # Review Focus 4
    assert focus_choices(World()) == []
```

- [ ] **Step 2: Run** → FAIL. - [ ] **Step 3: Implement.** - [ ] **Step 4: Run** `pytest -q -m "not gl"`; `spacesim --frames 120` exits 0. - [ ] **Step 5: Commit** — `feat(app): Bodies menu, context menus, remove confirmation, focus dropdown`

---

### Task 10: Time toolbar, Simulation menu, Settings

**Files:**
- Modify: `src/spacesim/app/format.py`, `src/spacesim/app/panels.py`, `src/spacesim/app/main.py`, `src/spacesim/app/viewport.py`
- Test: `tests/app/test_format.py`, `tests/app/test_session.py`

**Interfaces:**
- Consumes: `WARP_STEPS`, `session.reset_to_start`, `Scenario.epoch`.
- Produces:
  - `format.warp_label(warp: float) -> str` — sim time per real second in the largest whole unit: `0.1 → "1 s = 0.1 s"`, `1 → "1 s = 1 s"`, `100 → "1 s = 1.7 min"`, `1e4 → "1 s = 2.8 h"`, `1e5 → "1 s = 1.2 d"`, `1e7 → "1 s = 116 d"`.
  - `format.sim_clock(epoch: datetime | None, t: float) -> str` — `"2000-01-01 12:00:00 UTC"` when an epoch exists, else `"T+ " + format_duration(t)`.
  - `session.apply_settings(state, name: str, max_dt: float, max_substeps: int, start_paused: bool) -> None` (validates like `Simulation.__init__`, raises `ValueError` with the field name; marks dirty). `Scenario` gains `start_paused: bool = False` (scenario key `start_paused`, round-tripped; `main` and `new_simulation`/`open` honour it).
  - A toolbar docked above the viewport (replaces the Time panel): Play/Pause button, speed slider over `WARP_STEPS` indices labelled with `warp_label`, `sim_clock`, the warp-limited indicator.
  - Menu **Simulation**: Play/Pause (Space; label toggles), Speed ▸ radio items, Reset to start (Ctrl+R), Settings… (modal: name, max step, max substeps, start paused; errors shown inline).

- [ ] **Step 1: Write the failing tests** — the `warp_label` and `sim_clock` cases above; `apply_settings` rejects `max_dt = 0` with "max step" in the message and round-trips `start_paused` through save/load.
- [ ] **Step 2: Run** → FAIL. - [ ] **Step 3: Implement.** - [ ] **Step 4: Run** `pytest -q -m "not gl"`; `spacesim --frames 120` exits 0. - [ ] **Step 5: Commit** — `feat(app): time toolbar, Simulation menu, settings`

---

### Task 11: New simulation dialog and unsaved-changes prompts

**Files:**
- Modify: `src/spacesim/app/panels.py`, `src/spacesim/app/dialogs.py`, `src/spacesim/app/main.py`, `src/spacesim/app/session.py`, `src/spacesim/app/viewport.py`
- Test: `tests/app/test_session.py`

**Interfaces:**
- Consumes: `session.new_simulation`, `Template`, `CentralBody`, `dirty`.
- Produces:
  - `class Pending(StrEnum): NEW, OPEN, QUIT`; `AppState.pending: Pending | None = None`.
  - `session.request(state, action: Pending) -> bool` — returns True if the action may run now (not dirty); otherwise stores it in `state.pending` (the prompt opens) and returns False.
  - `session.resolve(state, choice: Literal["save", "discard", "cancel"], save_fn) -> Pending | None` — "save" calls `save_fn(state)` and returns the pending action only if the save left `dirty == False` (a cancelled Save As keeps the prompt's action cancelled); "discard" returns it; "cancel" returns None. Always clears `state.pending`.
  - File menu: New… (Ctrl+N), Open… (Ctrl+O), Save (Ctrl+S), Save As…, Quit — New/Open/Quit go through `request`. A modal "Unsaved changes" — "Save changes to <name>?" with Save / Don't save / Cancel.
  - The window's close button: in `per_frame`, if `runner_params.app_shall_exit` became True while dirty and no prompt is open, set it back to False and call `request(QUIT)`. If hello_imgui cannot veto this way (the flag is acted on before `show_gui` runs), record a ruling in the ledger and leave the close button unprompted; File ▸ Quit still prompts.
  - New… modal: Name, Starting point (Empty / Single planet / Earth–Moon / Solar system); for Single planet: name, mass (+unit), radius (+unit), day length, texture (combo + Browse). Create → `new_simulation`.

- [ ] **Step 1: Write the failing tests**

```python
def test_request_runs_immediately_when_clean(): ...
def test_request_defers_when_dirty_and_discard_returns_action(): ...
def test_save_choice_returns_action_only_if_save_succeeded():
    s = _dirty_state()
    session.request(s, Pending.OPEN)
    assert session.resolve(s, "save", lambda st: None) is None       # Save As cancelled: still dirty
    session.request(s, Pending.OPEN)
    assert session.resolve(s, "save", lambda st: st.take_snapshot()) is Pending.OPEN
def test_cancel_returns_none_and_clears_pending(): ...
```

- [ ] **Step 2: Run** → FAIL. - [ ] **Step 3: Implement.** - [ ] **Step 4: Run** `pytest -q -m "not gl"`; `spacesim --frames 120` exits 0. - [ ] **Step 5: Commit** — `feat(app): New simulation and unsaved-changes prompts`

---

### Task 12: Lighting & display panel and settings persistence

**Files:**
- Create: `src/spacesim/app/settings.py`
- Modify: `src/spacesim/app/panels.py`, `src/spacesim/app/main.py`, `.gitignore`
- Test: `tests/app/test_settings.py`

**Interfaces:**
- Consumes: `RenderOptions` fields and `LightMode`, `COLOR_TEMPERATURES` (Task 6).
- Produces:
  - `SETTINGS_FILE = "spacesim_settings.toml"` in the same folder as the window layout file (`Path.cwd()`, hello_imgui's default ini folder); `.gitignore` gains it.
  - `load_options(path: Path) -> RenderOptions` — missing file, unreadable file, unknown keys or out-of-range values fall back per field to defaults (never raises); `save_options(options, path) -> None`. `main` loads on start and saves in `callbacks.before_exit`.
  - Dockable window "Lighting & display" (View ▸ Lighting & display…, closable now that the View menu can reopen it): intensity slider 30–500 % with a typed field, colour: temperature combo or "Custom" + `color_edit3`, ambient slider 0–50 %, Light source combo (Stars / Camera headlight / Fixed direction + azimuth/elevation sliders for the direction), and the toggles: Orbits, Trails, Labels, Exaggerate sizes, Minimum size (px), Trail length.
  - View settings never mark the scenario dirty.

- [ ] **Step 1: Write the failing tests** — round-trip of every field; a file with `light_intensity = "bright"` and `ambient = 9` loads with those two at defaults and the rest kept; a missing file returns `RenderOptions()`; a binary file returns defaults.
- [ ] **Step 2: Run** → FAIL. - [ ] **Step 3: Implement.** - [ ] **Step 4: Run** `pytest -q`; `spacesim --frames 120` exits 0. - [ ] **Step 5: Commit** — `feat(app): Lighting & display panel with persisted settings`

---

### Task 13: Docs, roadmap, screenshot, parity check

**Files:**
- Modify: `README.md`, `CONTRIBUTING.md`, `docs/superpowers/specs/2026-12-16-spacesim-v2-design.md` (roadmap), `docs/screenshot.png`

- [ ] **Step 1:** README: update the controls table (Ctrl+N, Ctrl+A, Ctrl+R, Home, F, Delete opens a confirmation), menus (File, Edit→Bodies, Simulation, View), the orbit editor and its 2D preview, Add body kinds, Lighting & display, the new scenario keys (`epoch`, `frame`, `start_paused`, `emits_light`). Fix the Phase 2 deferred minors: CONTRIBUTING mentions the `world.invalidate()` rule; README "Add body" wording matches the dialog.
- [ ] **Step 2:** Roadmap: Phase 3 row → "3A Friendly controls (this plan) / 3B Spaceflight"; Phase 5 gains "drag orbits and manoeuvre nodes directly in the 3D view".
- [ ] **Step 3:** New `docs/screenshot.png` (< 500 KB) of earth_moon with the Inspector's orbit editor open, taken with `final_app_window_screenshot()` after `hello_imgui.run` returns, ≤ 300 frames, no mouse input.
- [ ] **Step 4:** Parity table in the task report: every v1 control listed in spec §1/§6 (Play/Pause, speed, Reset to t=0, Reset all → New ▸ Empty, Add satellite, Configure/Remove per satellite, Camera target, light intensity, colour temperature, custom colour, planet as light source → Emits light, orbit preview, a/e bounds, New simulation with planet settings, texture browse) → the v2 code path and covering test.
- [ ] **Step 5:** `pytest -q` and `ruff check .` pass; commit — `docs: Phase 3A controls, roadmap, screenshot`
