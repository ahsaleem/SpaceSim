# Phase 4A: Drag and J2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Imported satellites stay near their real tracks for days. Earth's J2 oblateness and an exponential atmosphere act as perturbing accelerations, and each scenario can switch them off.

**Architecture:**
- A pure-NumPy module `core/perturbations.py` computes J2 and drag accelerations from cached World arrays.
- `leapfrog` adds them to gravity when the Simulation's `perturbations` flag is on, so substeps, burns, the predictor and the CLI all inherit them.
- Scenario keys, TLE B\* and two app controls expose the fields.

**Tech Stack:** Python 3.12, NumPy, sgp4, imgui-bundle, pytest, ruff.

**Spec:** `docs/superpowers/specs/2026-12-17-phase4a-drag-and-j2-design.md`

## Global Constraints

- core never imports render or app; render never imports imgui_bundle. App logic lives in pure functions over AppState.
- SI units internally. Every typed field uses `parse_quantity`.
- UI text is ASCII only: "Delta-v", "...", "-".
- Call `world.invalidate()` after hand edits.
- `ruff check .` is clean. `ruff format` is not a gate; do not run it.
- GUI runs only as `spacesim --frames <=300`, with no input.
- Commits use the repo's configured no-reply identity. Never add `hifdbvuiasbifj.jpg` or `hkdkjsbfjhdsi.jpg`.
- Earth constants:
  - `EARTH_J2 = 1.08263e-3`
  - J2 reference radius = the body's `radius`
  - pole = +z in `frame = "equatorial"` scenarios, and `equatorial_to_ecliptic((0, 0, 1))` in `"ecliptic"` scenarios
- Atmosphere: Vallado Table 8-4 piecewise-exponential density, 0–1000 km.
  - Above 1,000 km, use the last row.
  - At or above `DRAG_CEILING = 2_000 km` altitude the density is 0.
  - Below 0 km, use the sea-level row.
  - The air co-rotates with ω = 2π/`rotation_period` about the pole (ω = 0 when the period is 0).
- Drag acceleration: `a = -0.5 · ρ · drag · |v_rel| · v_rel`, where `drag` is Cd·A/m in m²/kg and `v_rel = v − ω × r`.
- J2 acceleration on a body at offset `r` from an oblate body, with unit pole `k` and `z = r·k`:
  `a = −(3/2)·J2·μ·R²/|r|⁵ · [(1 − 5z²/|r|²)·r + 2z·k]`.
  - It is skipped for `|r| < 0.5·R`.
  - A massive target's reaction goes back on the oblate body: `−(m_target/m_oblate)·a`.
- TLE drag: `drag = 2·B*/0.15696615` when B\* > 0 and finite, otherwise `DEFAULT_DRAG = 0.01` m²/kg.
- Valid ranges: `0 <= drag <= 100` m²/kg and `0 <= j2 < 0.1`. Anything else, including NaN or inf, is rejected with a ValueError naming the field.

## Review Focus

1. **Bodies at or inside the oblate body or the atmosphere floor.** A satellite at r ≈ 0 from Earth's centre, or below 0 km, produces finite accelerations. There is no NaN, and the existing collision handling ends it. Tests are in Tasks 1 and 2.
2. **Re-entry.** A 120 km orbit decays and ends in a CollisionEvent with Earth within a bounded number of steps. There is no NaN and no dt collapse loop. The test is in Task 2.
3. **Toggling "Drag and J2" mid-run.** The next step uses the new forces, because the cached acceleration is dropped. Tests are in Tasks 2 and 5.
4. **Old scenario files and saves.** A file without the new keys loads and runs bit-identically with perturbations on or off. Saving writes no new keys for bodies that don't use them. The test is in Task 3.
5. **About 1,000 imported satellites.** `perturbation_accelerations` is vectorised over bodies. A 1,000-satellite world evaluates in under 5 ms, a coarse bound with 10× headroom. The test is in Task 1.

---

### Task 1: Perturbation physics module

**Files:**
- Create: `src/spacesim/core/perturbations.py`, `tests/core/test_perturbations.py`
- Modify: `src/spacesim/core/bodies.py` (fields), `src/spacesim/core/world.py` (cached arrays)

**Interfaces:**
- Produces, in `bodies.py`:
  - New `Body` fields: `j2: float = 0.0`, `pole: tuple[float, float, float] = (0.0, 0.0, 1.0)`, `atmosphere: bool = False`, `drag: float = 0.0`.
  - `__post_init__` validates the ranges in Global Constraints and normalises `pole`. A zero-length pole raises.
  - `EARTH_J2 = 1.08263e-3`.
- Produces, in `world.py`: cached arrays `j2`, `pole` (N×3), `atmosphere` (bool), `drag`, `radius` and `spin` (ω in rad/s, 0 when the period is 0), built like `mu`.
- Produces, in `perturbations.py`:
  - `DENSITY_TABLE: tuple[tuple[float, float, float], ...]` holds (base altitude m, ρ0 kg/m³, scale height m), copied from Vallado Table 8-4 (28 rows, 0 km to 1000 km).
  - `DRAG_CEILING = 2.0e6`, `DEFAULT_DRAG = 0.01`.
  - `density(alt: np.ndarray) -> np.ndarray` is vectorised.
  - `j2_accelerations(world: World, pos: np.ndarray) -> np.ndarray` returns (N, 3).
  - `drag_accelerations(world: World, pos: np.ndarray, vel: np.ndarray) -> np.ndarray` returns (N, 3). It acts on test particles only, inside the nearest atmosphere body they are within `DRAG_CEILING` of.
  - `perturbation_accelerations(world, pos, vel) -> np.ndarray` is the sum. It returns zeros quickly when no body has `j2 > 0` or `atmosphere`.
  - `drag_timescale(world: World) -> float` is min over dragged bodies of |v_rel|/|a_drag|, and inf if there are none.

- [ ] **Step 1: Write the failing tests**
  - `test_density_table_rows`: `density(0) == 1.225`, `density(400e3)` is within 1 % of `3.725e-12`, `density(2.5e6) == 0`, `density(-1e3) == 1.225`, and the result is monotonic non-increasing over 0–2,000 km.
  - `test_j2_matches_potential_gradient`: compare against a central-difference gradient of U = −(μ/r)·J2·(R/r)²·(3z²/r² − 1)/2 at three points (equatorial, polar, 45°), with relative error < 1e-6.
  - `test_j2_on_equator_points_inward_extra`: at z = 0 the J2 acceleration is antiparallel to r.
  - `test_j2_ecliptic_pole_rotates_field`: the same configuration expressed with a rotated pole and position gives the rotated acceleration.
  - `test_j2_skipped_near_centre`: a body at |r| = 0.1·R gets zero J2, and every value is finite.
  - `test_j2_reaction_on_oblate_body_for_massive_target`: the momentum sum Σ m·a over the two massive bodies is ≈ 0.
  - `test_drag_opposes_relative_velocity`: with ω = 0, a is antiparallel to v and has magnitude 0.5·ρ·drag·v².
  - `test_drag_uses_corotating_air`: a satellite at rest in the co-rotating frame (v = ω × r) gets zero drag.
  - `test_drag_only_test_particles_inside_ceiling`: a moon inside the atmosphere gets no drag, and a satellite at 2,500 km gets no drag.
  - `test_no_perturbing_bodies_returns_zeros`.
  - `test_body_rejects_bad_physics_fields`: parametrised over drag −1, 101, NaN and inf; j2 −0.1, 0.1 and NaN; and pole (0, 0, 0).
  - `test_perturbations_vectorised_1000_sats`: Earth with J2 and an atmosphere, plus 1,000 satellites at random LEO positions. One evaluation takes < 5 ms, measured as the best of 5.
- [ ] **Step 2: Run** `pytest tests/core/test_perturbations.py -v`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement.** Build the Body fields, the cached arrays and the module. Use one NumPy pass per oblate or atmosphere body; there are 1–2 such bodies in practice. Add `world.invalidate()`-safe cache keys.
- [ ] **Step 4: Run** `pytest -q -m "not gl"` and `ruff check .`. Expected: PASS.
- [ ] **Step 5: Commit** with `feat(core): J2 and atmospheric drag accelerations`.

### Task 2: Wire perturbations into the integrator, timestep and predictor

**Files:**
- Modify: `src/spacesim/core/integrators.py`, `src/spacesim/core/simulation.py`, `src/spacesim/core/prediction.py`
- Test: `tests/core/test_perturbed_orbits.py`

**Interfaces:**
- Consumes `perturbation_accelerations` and `drag_timescale` from Task 1.
- Produces:
  - `leapfrog(world, dt, softening=0.0, perturb: bool = False)`. Each kick uses gravity plus `perturbation_accelerations(world, pos, vel_at_that_kick)`. The cached acc includes the perturbations.
  - `Simulation.__init__(..., perturbations: bool = True)` and the attribute `sim.perturbations`.
  - `next_dt` additionally caps dt at `0.1 * drag_timescale(world)` when perturbations are on.
  - Setting `sim.perturbations` is the only way to toggle them. A property setter calls `world.invalidate()`.
  - `Predictor` passes `perturbations=sim.perturbations` to its private Simulation.

- [ ] **Step 1: Write the failing tests**
  - `test_nodal_regression_matches_j2_theory`: Earth only (M_EARTH, R = 6.371e6, J2 = EARTH_J2, no atmosphere) and a 400 km circular orbit at i = 51.6°. Run 1 day at max_dt 10 s and sample RAAN every 600 s. The linear-fit rate is within 2 % of −(3/2)·n·J2·(R/p)²·cos i.
  - `test_drag_decays_300km_orbit`: Earth with an atmosphere and no J2, and a satellite at 300 km circular with drag 0.01. After 1 day the mean semi-major axis has dropped by an amount within 25 % of ρ(300 km)·drag·sqrt(μ·a)·86400. Average a over the last orbit.
  - `test_high_orbit_unaffected_by_drag`: at 3,000 km altitude, |a_on − a_off| < 1 m after 1 day.
  - `test_reentry_ends_in_collision`: a 120 km orbit with drag 0.05, run with `run_until(t + 1 day, max_steps=200_000)`. It produces a CollisionEvent with Earth before the cap, all states stay finite, and there is no zero-length step loop: the step count is < max_steps.
  - `test_toggle_drops_cached_acceleration`: step once with perturbations on, set `sim.perturbations = False`, and step again. The second step matches a fresh plain-gravity sim from the same state bit for bit.
  - `test_no_perturbing_bodies_bit_identical`: earth_moon without the new keys, 1,000 steps with perturbations on vs off, gives identical pos/vel arrays.
  - `test_prediction_matches_live_with_perturbations`: the existing live-vs-prediction bit-exact test, repeated with Earth J2 and an atmosphere on.
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `pytest -q -m "not gl"`. Expected: PASS. All existing tests stay green, because nothing in a bundled scenario has J2 yet.
- [ ] **Step 5: Commit** with `feat(core): integrate drag and J2 into stepping and prediction`.

### Task 3: Scenario keys, bundled scenarios and templates

**Files:**
- Modify: `src/spacesim/core/scenario.py`, `scenarios/earth_moon.toml`, `scenarios/solar_system.toml`, `scenarios/leo_to_geo.toml`, `src/spacesim/app/session.py` (`CentralBody`), `src/spacesim/app/add_body.py:319`
- Test: `tests/core/test_scenario.py`, `tests/app/test_session.py`

**Interfaces:**
- Consumes the Body fields (Task 1) and `Simulation(perturbations=...)` (Task 2).
- Produces:
  - Body keys `j2` (float), `pole` (3 floats), `atmosphere` (bool) and `drag` (a number or a quantity string in m²/kg), plus the top-level key `perturbations` (bool, default true).
  - When `pole` is absent, the loader sets it from the scenario frame (see Global Constraints).
  - The saver writes:
    - `j2` only if it is > 0;
    - `pole` only if it differs from the frame default by more than 1e-9;
    - `atmosphere` only if true;
    - `drag` only if it is > 0;
    - `perturbations = false` only when off.
  - Bundled scenarios: Earth gets `j2 = 1.08263e-3` and `atmosphere = true` in all three files. The stage in leo_to_geo keeps drag 0.
  - `CentralBody` gains `j2: float = EARTH_J2` and `atmosphere: bool = True`. The builder at add_body.py:319 passes those values only when the name is "Earth", and 0 and False otherwise. The single-planet template copies them onto the Body.

- [ ] **Step 1: Write the failing tests**
  - `test_physics_keys_round_trip`
  - `test_pole_defaults_by_frame`: for equatorial and ecliptic, check (0, sin ε, cos ε).
  - `test_bad_physics_values_are_scenario_errors`: NaN drag, negative j2 and a zero pole each give a readable ScenarioError.
  - `test_old_file_saves_without_new_keys`
  - `test_perturbations_flag_round_trip`
  - `test_bundled_earth_has_j2_and_atmosphere`, for all three files.
  - `test_bundled_leo_to_geo_reaches_geo`: the existing test must stay green with J2 on. If it fails, record the new a/e in the report and loosen only e, to < 0.03.
  - `test_single_planet_template_earth_physics`, and `test_custom_central_body_has_no_j2`.
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `pytest -q -m "not gl"`. Expected: PASS.
- [ ] **Step 5: Commit** with `feat: scenario keys for drag and J2; Earth ships with both`.

### Task 4: TLE drag from B\* and the SGP4 comparison

**Files:**
- Modify: `src/spacesim/core/tle.py`, `src/spacesim/app/tle_import.py`
- Test: `tests/core/test_tle.py`, `tests/core/test_perturbed_orbits.py`, `tests/app/test_tle_import.py`

**Interfaces:**
- Consumes `DEFAULT_DRAG` (Task 1) and `TleRecord` (3B).
- Produces:
  - `tle_drag(rec: TleRecord) -> float`, following the Global Constraints formula. It reads B\* via `Satrec.twoline2rv(...).bstar`.
  - `import_records` sets `drag=tle_drag(rec)` on each new satellite.

- [ ] **Step 1: Write the failing tests**
  - `test_tle_drag_from_positive_bstar`: B\* 1e-4 gives 2e-4/0.15696615.
  - `test_tle_drag_default_for_nonpositive_bstar`: the ISS fixture's B\* is −1.1606e-5, so the result is 0.01.
  - `test_import_sets_drag`
  - `test_iss_tracks_sgp4_better_with_perturbations`:
    - Use an equatorial Earth-only world (M_EARTH, R = 6.371e6, J2, atmosphere, rotation_period 86164.1).
    - Place the ISS fixture state at its epoch, with drag from `tle_drag`.
    - Propagate 3 days with perturbations on, then again with them off, and compare each with `tle_state(epoch + 3 d)`.
    - Assert `err_off >= 10 * err_on`, and that `err_on < 200 km`.
    - Print both numbers, and record them in the report.
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `pytest -q -m "not gl"`. Expected: PASS.
- [ ] **Step 5: Commit** with `feat: TLE drag from B* and SGP4 tracking check`.

### Task 5: App controls and docs

**Files:**
- Modify: `src/spacesim/app/session.py` (`apply_settings`), `src/spacesim/app/panels.py` (the Settings checkbox and an Inspector "Physics" section), `src/spacesim/app/commands.py`, `README.md`, `docs/superpowers/specs/2026-12-16-spacesim-v2-design.md` (roadmap)
- Test: `tests/app/test_settings.py`, `tests/app/test_commands.py`, `tests/app/test_imgui_smoke.py`

**Interfaces:**
- Consumes `sim.perturbations` (Task 2) and the Body fields (Task 1).
- Produces:
  - `apply_settings(..., perturbations: bool)`, with the Settings checkbox labelled "Drag and J2".
  - `commands.set_physics(state, body_id, *, j2: float | None = None, atmosphere: bool | None = None, drag: float | None = None) -> None`. It validates as Body does, raising ValueError with no change, then calls `world.invalidate()` and `state.mark_dirty()`.
  - Inspector "Physics" section:
    - Planets, moons and stars get a "J2" field and an "Atmosphere" checkbox.
    - Satellites and asteroids get a "Drag (Cd*A/m)" field in m²/kg.
    - Errors show inline, as in other Inspector fields.

- [ ] **Step 1: Write the failing tests**
  - `test_settings_toggle_perturbations_invalidates`
  - `test_set_physics_validates_and_marks_dirty`: parametrised over drag NaN, −1 and 101; j2 −1; a valid value marks the state dirty and invalidates.
  - `test_inspector_physics_section_smoke`: headless imgui over a planet with J2 and a satellite with drag, using the existing smoke fixture.
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement.**
  - README: add a "Drag and J2" subsection with what it models, the switch, the scenario keys and the TLE B\* rule, and replace the 3B drift caveat.
  - Roadmap: mark 4A done in the Phase 4 row and remove J2 from Phase 5.
  - Update the TLE dialog's drift note to "Imported satellites feel Earth's J2 and a simple atmosphere, so they stay near their real tracks for days but slowly drift."
- [ ] **Step 4: Run** `pytest -q`, `ruff check .` and `spacesim --frames 120`. Expected: PASS / exit 0.
- [ ] **Step 5: Commit** with `feat(app): Drag and J2 switch and Inspector physics fields; docs`.
