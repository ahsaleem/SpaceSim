# Phase 4B: Celestial Zoo Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add asteroid belts (with level of detail), planetary rings, comets with tails and binary-star support, plus the bundled scenarios that show them off. Looking cool comes first and accuracy second.

**Architecture:**
- Belts are kinematic Kepler particle sets on `World`. A vectorised NumPy step positions every rock relative to its parent or parent pair. Far away, a belt fades into a single band.
- Rings and comets are Body fields with their own render passes.
- A small `orbit_reference` helper gives circumbinary bodies a barycentric orbit line.

**Tech Stack:** Python 3.12, NumPy, ModernGL (GLSL 330), imgui-bundle, pytest, ruff.

**Spec:** `docs/superpowers/specs/2026-12-17-phase4b-celestial-zoo-design.md`

## Global Constraints

- **Layering:** core never imports render or app. render never imports imgui_bundle. App logic lives in pure functions over AppState.
- **Units and text:** SI units internally. Typed fields go through `parse_quantity`. UI text is ASCII only ("...", "-").
- **World edits:** call `world.invalidate()` after hand edits to bodies.
- **Tooling:**
  - `ruff check .` must be clean. `ruff format` is not a gate; do not run it.
  - Run the GUI only as `spacesim --frames <=300`, with no input.
  - Stage files by name, never with `git add -A`.
  - Never add `hifdbvuiasbifj.jpg` or `hkdkjsbfjhdsi.jpg`.
- **Belt limits:**
  - `MAX_BELT_COUNT = 20_000` per belt and `MAX_TOTAL_ROCKS = 50_000` per world.
  - `0 < inner < outer`.
  - `0 <= max_e <= 0.3`, `0 <= spread <= 90°`, `0 <= tilt <= 180°`.
  - Every value must be finite.
- **Kepler solve:** fixed 6 Newton iterations from `E0 = M + e·sin M`. The mean anomaly is `(M0 + n·t) mod 2π` in float64, with `n = sqrt(mu/a³)`.
- **Belt level of detail:** `s` = the belt's projected outer diameter in pixels.
  - Rocks are fully drawn when `s >= 600`.
  - Only the band is drawn when `s <= 200`.
  - Between the two, crossfade linearly.
  - When rock alpha is 0, `belt_positions` is not called at all.
- **Rings:**
  - `inner >= body.radius`, `inner < outer`, `0 <= opacity <= 1`.
  - The ring plane is perpendicular to `body.pole`.
  - The planet shadows its rings for each light (up to `MAX_LIGHTS = 4`).
- **Comet tails:**
  - The ion tail points away from the flux-weighted sum of star directions, where weight = luminosity / r².
  - Tail length is `min(0.3·r_star, 1e11 m) · min(1, (1 AU / r_star)²)`. The tail is not drawn beyond 5 AU or when there is no star. The coma is always drawn, at least 8 px.
  - The dust tail curves from the anti-star direction toward `−v` over its length.
- **Belt parents:**
  - A belt's parent is one body id, or a pair of ids `(a, b)`. A pair means the barycentre of `a` and `b`, with `mu = mu_a + mu_b`.
  - A removed parent removes the belt and posts the Notice `"{belt}: removed with {parent}"`.
  - An absorbed parent re-parents the belt to the absorber.
  - When the parent's mu changes by more than 1e-9 relative, the belt re-epochs so rock positions stay continuous.
- **Circumbinary reference:**
  - The rule applies when body X's primary P (from `find_primary`) has a massive companion Q such that `find_primary(Q) == P` or `find_primary(P) == Q`, and `|X − P| > 3·|P − Q|`.
  - Then X's orbit reference is the barycentre of P and Q with `mu = mu_P + mu_Q + mu_X`.
  - Otherwise the reference is P, as today.

## Review Focus

1. **A belt parent disappears or merges mid-run.** The belt goes away with a Notice, or follows the absorber. Nothing raises KeyError in render, the Bodies menu or the Inspector. Tests: Tasks 1 and 7.
2. **Invalid or oversized belts.**
   - Hand-edited TOML over 50,000 rocks gives a readable ScenarioError, not a crash or a hang.
   - The same goes for `inner >= outer`, e = 0.5 and NaN.
   - The Add Belt dialog refuses with a message.
   - Tests: Tasks 1, 2 and 7.
3. **Camera far away, very close, or inside a belt or ring plane.** The LOD crossfade never shows a gap. Rings seen edge-on draw nothing broken. There are no NaN vertices when a comet sits exactly at the star or has zero velocity. Tests: Tasks 4, 5 and 6.
4. **Frame cost with 50,000 rocks.**
   - The CPU microbenchmark for `belt_positions` (20,000 rocks, best of 5) must come in under 10 ms.
   - Band-only LOD must skip the rock maths. Test this with a monkeypatch that raises.
   - Tests: Tasks 1 and 4.
5. **Old scenarios and saves.** Files without the new keys load and save unchanged. A binary-star scenario's planet keeps a stable orbit reference with no flipping between stars over a full binary period. Tests: Tasks 2 and 3.

---

### Task 1: Belt core

**Files:**
- Create: `src/spacesim/core/belts.py`, `tests/core/test_belts.py`
- Modify: `src/spacesim/core/world.py` (`belts` list, `copy`, removal), `src/spacesim/core/collisions.py` (re-parent on absorb)

**Interfaces:**
- Produces:
  - `@dataclass Belt(name: str, parent: int | tuple[int, int], inner: float, outer: float, count: int, max_e: float = 0.1, tilt: float = 0.0, spread: float = 0.05, color: tuple[float, float, float] = (0.6, 0.55, 0.5), seed: int = 0, id: int = -1, mu: float = 0.0)`. It validates against Global Constraints in `__post_init__` and raises ValueError naming the field.
  - `belt_elements(belt) -> dict[str, np.ndarray]` holds the per-rock `a`, `e`, `i`, `raan`, `argp` and `M0`. It is deterministic from `seed`, built with `np.random.default_rng(seed)`, and cached on the belt.
    - `a` is uniform in area between inner and outer.
    - `e` is uniform in [0, max_e].
    - `i` is `tilt + |N(0, spread)|` clipped to [0, π].
    - The angles are uniform.
  - `parent_state(world, belt) -> tuple[np.ndarray, float]` returns the parent (or pair-barycentre) position and mu.
  - `belt_positions(world, belt) -> np.ndarray` returns (count, 3) world positions at `world.time`.
  - `World.belts: list[Belt]` and `World.add_belt(belt) -> int`, which assigns ids from a separate counter and sets `belt.mu` from the parent.
  - `World.remove_belt(belt_id) -> Belt`.
  - `World.copy(drop=..., drop_belts: bool = False)`.
  - `World.remove(body_id)` drops belts parented to that body (or pair member) and returns or posts Notices through `World.pending_notices: list[str]`, which the Simulation drains into `sim.events` as `Notice`.
  - Absorbing re-parents the belt to the absorber, and `sync_belt_mu(world)` re-epochs. `Simulation.step` calls it after collisions.

- [ ] **Step 1: Write the failing tests**
  - `test_belt_validation`, parametrised over every invalid case in Global Constraints.
  - `test_elements_deterministic_from_seed`
  - `test_positions_on_kepler_orbits`: each rock's radius from the parent stays in `[a(1−e), a(1+e)]`, and one rock matches `kepler.elements_to_state` to within 1 m.
  - `test_pair_parent_uses_barycentre_and_summed_mu`
  - `test_positions_follow_moving_parent`
  - `test_total_rock_cap_enforced_by_add_belt`
  - `test_parent_removed_drops_belt_with_notice`
  - `test_parent_absorbed_reparents_and_is_continuous`: positions just before and after the merge differ by less than 1e-6 of the radius.
  - `test_copy_carries_belts_and_drop_belts`
  - `test_belt_positions_20k_under_10ms`: best of 5. Print the measured time.
- [ ] **Step 2: Run** `pytest tests/core/test_belts.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `pytest -q -m "not gl"` and `ruff check .`. Expected: PASS.
- [ ] **Step 5: Commit** with `feat(core): kinematic asteroid belts`.

### Task 2: Rings, comet flag and scenario I/O

**Files:**
- Modify: `src/spacesim/core/bodies.py`, `src/spacesim/core/scenario.py`
- Test: `tests/core/test_scenario.py`, `tests/core/test_belts.py`

**Interfaces:**
- Consumes `Belt` and `World.add_belt` from Task 1.
- Produces:
  - `@dataclass(frozen=True) Rings(inner: float, outer: float, color: tuple[float, float, float] = (0.85, 0.8, 0.7), opacity: float = 0.8)`. It validates its own values; the radius check happens in Body.
  - New `Body` fields `rings: Rings | None = None` and `comet: bool = False`. `comet` is only allowed on the SATELLITE or ASTEROID kinds, and is ValueError otherwise.
  - TOML:
    - `rings = { inner = "...", outer = "...", color = [...], opacity = 0.8 }` on a body.
    - `comet = true` on a body.
    - A top-level `[[belt]]` with `name`, `parent` (a name, or a list of two names), `inner`, `outer`, `count`, `max_e`, `tilt` (deg), `spread` (deg), `color` and `seed`.
  - Saving writes these keys only when they are used.
  - Going over `MAX_TOTAL_ROCKS` gives `ScenarioError("belts total N rocks; the limit is 50,000")`.

- [ ] **Step 1: Write the failing tests**
  - `test_rings_round_trip`
  - `test_rings_inner_below_radius_rejected`
  - `test_comet_flag_round_trip_and_kind_check`
  - `test_belt_round_trip_single_and_pair_parent`
  - `test_belt_unknown_parent_is_scenario_error`
  - `test_belts_over_total_cap_is_scenario_error`
  - `test_old_file_saves_without_new_keys`
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `pytest -q -m "not gl"`. Expected: PASS.
- [ ] **Step 5: Commit** with `feat(core): rings, comet flag and belts in scenario files`.

### Task 3: Circumbinary orbit reference

**Files:**
- Modify: `src/spacesim/core/hierarchy.py`, `src/spacesim/render/renderer.py` (orbit lines), and any app caller of `osculating_elements` (grep)
- Test: `tests/core/test_hierarchy.py`

**Interfaces:**
- Produces:
  - `orbit_reference(world, body_id) -> tuple[np.ndarray, np.ndarray, float, int] | None` returns `(centre_pos, centre_vel, mu, primary_id)`, following the Global Constraints rule.
  - `osculating_elements` uses it, keeping its return type `(primary_id, elements)`.
  - The renderer's orbit line is centred on `centre_pos − origin`, not on the primary body.
  - `find_primary` is unchanged.

- [ ] **Step 1: Write the failing tests**
  - `test_single_star_reference_unchanged`: the elements are bit-identical to before for earth_moon and solar_system bodies.
  - `test_circumbinary_planet_uses_pair_barycentre`: in a binary with separation d, a planet at 6d gets the barycentre and summed mu.
  - `test_s_type_planet_keeps_its_star`: a planet at 0.1d around star A keeps A.
  - `test_reference_stable_over_binary_period`: sample 50 times over one binary period. The primary_id and the "uses barycentre" flag never change.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `pytest -q -m "not gl"`. Expected: PASS.
- [ ] **Step 5: Commit** with `feat(core): circumbinary bodies orbit the pair's barycentre`.

### Task 4: Belt rendering with level of detail

**Files:**
- Create: `src/spacesim/render/shaders/belt.vert`, `belt.frag`, `band.frag` (or reuse the ring shader from Task 5 if it is built first, but keep this task independent), `tests/render/test_belt_render.py`
- Create: `src/spacesim/render/belt_lod.py` (pure, no GL)
- Modify: `src/spacesim/render/renderer.py`

**Interfaces:**
- Consumes `belt_positions` and `parent_state` from Task 1.
- Produces:
  - In `belt_lod.py`: `rock_alpha(projected_diameter_px: float) -> float`, following the Global Constraints LOD rule. Band alpha is `1 − rock_alpha`.
  - `belt_projected_diameter(belt_centre, outer, view, proj, h) -> float`.
  - A renderer pass draws:
    - rocks as GL_POINTS, with size 1–3 px attenuated by distance, lit by up to 4 lights from `select_lights` (ambient only when there are none), with positions made camera-relative in float64 before the float32 upload;
    - the band as an annulus in the belt's mean plane (normal from `tilt`, about the scenario z), with a radial density profile `sin(π·(r − inner)/(outer − inner))` and alpha `band_alpha · 0.35`.
  - `RenderOptions.show_belts: bool = True`.

- [ ] **Step 1: Write the failing tests**
  - `test_rock_alpha_thresholds`: 1 at ≥ 600, 0 at ≤ 200, 0.5 at 400, and monotonic.
  - `test_band_only_skips_rock_maths`: monkeypatch `belt_positions` to raise. Rendering a far belt doesn't raise.
  - `test_projected_diameter_shrinks_with_distance`
  - GL test `test_belt_rocks_drawn_near_band_drawn_far`: render a belt close and far, and check for non-background pixels of the belt colour in both.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `pytest -q` and `spacesim --frames 120`. Expected: PASS / exit 0.
- [ ] **Step 5: Commit** with `feat(render): asteroid belts with a far-field band`.

### Task 5: Ring rendering

**Files:**
- Create: `src/spacesim/render/shaders/ring.vert`, `ring.frag`, `tests/render/test_ring_render.py`
- Modify: `src/spacesim/render/geometry.py` (annulus mesh), `src/spacesim/render/renderer.py`

**Interfaces:**
- Consumes `Body.rings` (Task 2) and `Body.pole` (4A).
- Produces:
  - `geometry.annulus(segments: int = 128) -> np.ndarray`: unit inner and outer radii are scaled in the shader.
  - A ring pass that is alpha-blended, depth-tested with no depth write, and drawn after opaque bodies. It uses:
    - procedural radial banding: `0.6 + 0.4·sin` of a few radial frequencies, plus a dark Cassini-like gap at 0.7 of the ring width;
    - per-light diffuse;
    - the planet's sphere shadow for each light, from an analytic ray–sphere test in the fragment shader.
  - `RenderOptions.show_rings: bool = True`.

- [ ] **Step 1: Write the failing tests**
  - `test_annulus_geometry`: the vertex count and the radii are 0 and 1 before scaling.
  - GL `test_ring_visible_around_planet`
  - GL `test_ring_shadowed_behind_planet`: light from +x and the ring in the xy plane. A ring pixel on −x behind the planet is darker than one on +y.
  - GL `test_edge_on_ring_no_artifacts`: the camera in the ring plane renders without NaN or a GL error, and with no ring pixels beyond 2 px thickness.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `pytest -q`. Expected: PASS.
- [ ] **Step 5: Commit** with `feat(render): planetary rings with planet shadow`.

### Task 6: Comet coma and tails

**Files:**
- Create: `src/spacesim/render/comet.py` (pure NumPy geometry), `tests/render/test_comet.py`
- Modify: `src/spacesim/render/renderer.py` (an additive ribbon pass that reuses the glow or line program where possible)

**Interfaces:**
- Consumes `Body.comet` (Task 2).
- Produces:
  - `AU = 1.495978707e11`.
  - `anti_star_direction(world, comet_id) -> np.ndarray | None`: a flux-weighted unit vector, or None when there are no stars or the vector has zero length.
  - `tail_length(r_star: float) -> float`, per Global Constraints. It is 0 beyond 5 AU.
  - `tail_ribbons(pos, vel, anti_star, length, camera_eye, width) -> tuple[np.ndarray, np.ndarray]` returns the ion and dust strips, each `(2·SEGMENTS, 3)`, with per-vertex alpha fading to 0 at the tip.
  - Draw pass: an additive coma glow of at least 8 px, and the strips, with the ion strip coloured (0.5, 0.7, 1.0) and the dust strip (1.0, 0.85, 0.55).
  - `RenderOptions.show_tails: bool = True`.

- [ ] **Step 1: Write the failing tests**
  - `test_tail_points_away_from_star`
  - `test_flux_weighting_between_two_stars`: a comet much nearer star A points away from A.
  - `test_no_star_no_tail`
  - `test_tail_zero_beyond_5_au`
  - `test_degenerate_inputs_are_finite`: covers the comet at the star's position, zero velocity, and the camera eye on the tail axis.
  - GL `test_comet_tail_drawn`
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `pytest -q`. Expected: PASS.
- [ ] **Step 5: Commit** with `feat(render): comets with ion and dust tails`.

### Task 7: App controls

**Files:**
- Create: `src/spacesim/app/belt_dialog.py`
- Modify: `src/spacesim/app/state.py`, `commands.py`, `panels.py` (Bodies menu, Inspector, Settings > Rendering), `main.py`, `viewport.py`
- Test: `tests/app/test_belts_app.py`, `tests/app/test_imgui_smoke.py`

**Interfaces:**
- Consumes Tasks 1, 2, 4, 5 and 6.
- Produces:
  - `AppState.selected_belt: int | None = None`. Selecting a belt clears `selected_id`, and selecting a body clears `selected_belt`. Both are cleared on scenario change.
  - Commands, each validating and raising ValueError with nothing changed, then marking dirty. `set_rings` invalidates the world.
    - `add_belt(state, parent, inner, outer, count, max_e, tilt, spread, color) -> int`
    - `edit_belt(state, belt_id, **fields)`, which regenerates from the same seed
    - `remove_belt(state, belt_id)`
    - `set_rings(state, body_id, rings: Rings | None)`
    - `set_comet(state, body_id, on: bool)`
  - The Bodies menu gets the "Add belt..." item and lists each belt under its parent (pair-parented belts under the heavier star) as `"{name} (belt, {count} rocks)"`.
  - The Inspector shows:
    - a Belt section for a selected belt, with editable fields and a Remove button;
    - a Rings section for planets, with an "Add rings" or "Remove rings" button and the inner, outer, opacity and color fields;
    - a "Comet" checkbox for asteroids and satellites.
  - Settings > Rendering gets the checkboxes "Belts", "Rings" and "Comet tails".
  - The Add belt dialog has a parent combo listing massive bodies plus "Pair: A + B" for each detected tight binary from Task 3's rule. The fields are parsed with `parse_quantity` and errors show inline.

- [ ] **Step 1: Write the failing tests**
  - `test_add_belt_validates_and_marks_dirty`
  - `test_add_belt_over_total_cap_refused`
  - `test_edit_belt_regenerates_same_seed`
  - `test_select_belt_clears_body_selection_and_vice_versa`
  - `test_belt_parent_removed_clears_selection`
  - `test_set_rings_and_comet_commands`
  - Headless imgui smoke: the Bodies menu with a belt, the Inspector for a belt, a ringed planet and a comet, the Add belt dialog, and the Settings Rendering toggles.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `pytest -q` and `spacesim --frames 120`. Expected: PASS / exit 0.
- [ ] **Step 5: Commit** with `feat(app): belts, rings and comets in the UI`.

### Task 8: Bundled scenarios, docs and screenshot

**Files:**
- Create: `scenarios/saturn.toml`, `scenarios/binary_star.toml`, `docs/zoo.png`
- Modify: `scenarios/solar_system.toml`, `README.md`, `docs/superpowers/specs/2026-12-16-spacesim-v2-design.md` (roadmap), `tests/core/test_scenario.py`

**Interfaces:**
- `saturn.toml` (equatorial frame, Saturn at the origin):
  - Saturn: mass 5.683e26 kg, radius 58,232 km, rotation_period 38,018 s, and a pole from RA 40.589°, Dec 83.537°. Because the frame is equatorial, the pole is the unit vector of those angles.
  - `rings = { inner = "74500 km", outer = "136780 km" }`.
  - Moons Mimas, Enceladus, Tethys, Dione, Rhea and Titan, on circular orbits at their real semi-major axes, with each moon's `i` relative to the ring plane set to 0.
- `binary_star.toml`:
  - Two stars of 1.0 and 0.8 M_sun on a 0.2 AU circular mutual orbit.
  - A planet at 1.5 AU circumbinary.
  - A belt with parent = the pair, 2.5–3.5 AU, 8,000 rocks.
  - `start_paused = true`.
- `solar_system.toml` gains:
  - "Main belt": parent Sun, 2.1–3.3 AU, 12,000 rocks, max_e 0.15, spread 6°.
  - "Halley's Comet": an asteroid with `comet = true`, a = 17.83 AU, e = 0.967, i = 162.3°, and plausible angles.

- [ ] **Step 1: Write the failing tests**
  - `test_bundled_saturn_loads_with_rings`
  - `test_bundled_binary_star_circumbinary_reference`
  - `test_solar_system_has_belt_and_halley`
  - `test_all_bundled_scenarios_under_rock_cap`
- [ ] **Step 2: Run.** Expected: FAIL. **Step 3: Write the scenarios.**
- [ ] **Step 4: Docs.**
  - README: add a "Celestial zoo" section covering belts and LOD, rings, comets, binary stars, the new scenario keys and the new toggles.
  - Roadmap: mark 4B done.
  - Screenshot: write a throwaway scratch script (≤ 300 frames, no input, never committed) to capture `docs/zoo.png` (< 500 KB) of saturn.toml or the solar-system belt. Open it to verify it.
- [ ] **Step 5: Run** `pytest -q`, `ruff check .` and `spacesim --frames 120`. Expected: PASS.
- [ ] **Step 6: Commit** with `feat: Saturn, binary-star and solar-system zoo scenarios; docs`.
