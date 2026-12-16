# Phase 3B: Spaceflight Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fly spacecraft. Engines with a propellant budget, instant burns, manoeuvre nodes that fire exactly on time, a predicted trajectory drawn around the craft's primary, a delta-v budget, and import of real satellites from TLEs.

**Architecture:**
- All physics and scheduling live in `core`. It gains these pure modules:
  - `propulsion.py`: rocket equation and burn frame.
  - `maneuvers.py`: applying burns, node timing.
  - `events.py`
  - `prediction.py`: an incremental predictor running an ordinary `Simulation` on a copy of the world.
  - `tle.py`: SGP4 wrapper.
- `Simulation.advance` is rebuilt on a new `run_until` that never steps past a scheduled node. So the live sim and the predictor fire burns through one code path.
- The app adds an Inspector Engine section, a per-frame prediction driver, and a TLE import dialog. The renderer draws the predicted path.

**Tech Stack:** Python ≥ 3.11, NumPy, imgui-bundle 1.93.101 (hello_imgui), ModernGL 5.13, tomllib/tomli-w, `sgp4` ≥ 2.23 (new), urllib (stdlib), pytest, ruff.

**Spec:** `docs/superpowers/specs/2026-12-16-phase3-controls-and-spaceflight-design.md`. This plan covers Part B (B1–B7), plus §9 items 2, 3, 4, 5 and 8. Phase 3A (Part A) is merged.

## Global Constraints

- **Import boundaries.** `core` never imports `render` or `app`. `render` never imports `imgui_bundle`. App logic lives in pure functions over `AppState`, with no imgui; widgets only draw and forward.
- **Invalidate after hand edits.** After any hand edit of `world.pos`, `world.vel` or `Body` fields, call `world.invalidate()`.
- **Units.**
  - SI internally: m, kg, s, rad, float64. Units appear only in the UI and in scenario files.
  - Every typed field uses `spacesim.core.units.parse_quantity`. Δv fields default to `"m/s"`, Isp to `"s"`, propellant to `"kg"`, and durations to `"s"`.
  - Non-finite or garbage input gives a readable message on that field and changes nothing.
- **Dependencies.** One new runtime dependency is allowed: `sgp4>=2.23`, in `[project].dependencies`. The unused `tle = ["skyfield>=1.46"]` extra is removed. Network access uses only `urllib.request`.
- **Scenario compatibility.** Scenario files stay backward compatible: every new key is optional. `dumps_scenario` → `loads_scenario` round-trips `engine`, `maneuver` and `pause_before_burn`. Reset to start restores propellant and nodes through that round-trip.
- **Engines only on test particles.** Engines and manoeuvre nodes are allowed only on test-particle kinds (`satellite`, `asteroid`).
- **Burn frame.** prograde = relative velocity, normal = r × v, radial = prograde × normal, which points outward on a circular orbit. It is evaluated at execution time, relative to `find_primary`.
- **Frame budget.** Work done per frame on prediction is bounded by a wall-clock slice of 4 ms (`PREDICTION_SLICE = 0.004`). The predictor never runs to completion inside one frame.
- **ASCII-only UI text.** The default imgui font lacks the glyphs, so write "Delta-v", "..." and "-" rather than "Δv", "…" and "−". This applies to labels, menu items, event texts and markers.
- **Tests.**
  - `pytest -m "not gl"` passes without a GPU and without network. GL tests carry `@pytest.mark.gl`. Network calls are injected and faked in tests.
  - `ruff check .` is clean.
- **GUI runs during development.** Use only `spacesim --frames N` with N ≤ 300. Never click or move the mouse.
- **Commits.** Line endings are LF. Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **Node timing edge cases.** A node at exactly `world.time`, two nodes at the same instant, or a node beyond this frame's step cap. Each fires exactly once, in time order. The sim never takes a zero-length step loop and never steps past a node. Tests are in Task 4.
2. **Craft or primary disappears.** The craft, or the body it orbits, is absorbed or removed while nodes are pending or a prediction is running.
   - Its nodes vanish with it.
   - The prediction ends with an impact marker, or is dropped by the app.
   - Nothing raises `KeyError`.
   - Tests are in Tasks 7 and 8.
3. **Propellant edge cases.** A zero-propellant engine, a plan bigger than the budget, a burn bigger than what's left, and NaN, inf or garbage typed into Δv, Isp or propellant.
   - A partial burn happens and logs "burn cut short: out of propellant".
   - The planned Δv shows red.
   - The bad field shows a readable error.
   - Tests are in Tasks 2 and 6.
4. **About 1,000 imported satellites.**
   - The predictor's world copy drops every test particle except the craft.
   - The encounter check is vectorised over massive bodies only.
   - One `Predictor.advance(0.004)` call returns within the slice plus one step.
   - Tests are in Task 7.
5. **TLE garbage and network failure.** Truncated lines, bad checksums, mismatched catalogue numbers, a binary file, a decayed satellite (an SGP4 error code), being offline, an HTTP error, or CelesTrak's "No GP data found".
   - Each bad set gets a readable message, and the good sets still import.
   - Nothing crashes, and the UI never blocks on the network.
   - Tests are in Tasks 9 and 10.

---

## File map

| File | Responsibility |
|---|---|
| `core/propulsion.py` (new) | `G0`, `Engine`, `Maneuver`, rocket equation, `burn_frame`. Pure: imports only numpy and units. |
| `core/events.py` (new) | `Event` protocol (`time`, `text`) and `Notice`. |
| `core/maneuvers.py` (new) | `BurnEvent`, `apply_burn`, `schedule`, `NodeAt`, `node_time`, `planned_delta_v`. |
| `core/prediction.py` (new) | `Predictor`, `PredictedPath`, `Marker`, `MarkerKind`, `BurnRecord`. |
| `core/tle.py` (new) | `TleRecord`, `TleError`, `parse_tle_text`, `tle_epoch`, `tle_state`, `equatorial_to_ecliptic`. |
| `core/bodies.py`, `world.py`, `simulation.py`, `scenario.py`, `collisions.py`, `kepler.py` | Body engine/node fields; `World.copy`; `run_until` and node firing; new scenario keys; `CollisionEvent.text`; `time_to_true_anomaly`. |
| `app/engine_panel.py` (new) | Inspector ▸ Engine section (imgui only). |
| `app/commands.py`, `format.py`, `state.py`, `session.py`, `panels.py` | Engine/node commands, `format_countdown`, prediction state, settings checkbox, event text. |
| `app/prediction_view.py` (new) | `update_prediction`, `prediction_markers`. Pure, no imgui. |
| `app/tle_import.py` (new) | `CELESTRAK_GROUPS`, `celestrak_url`, `fetch_text`, `FetchError`, `import_records`, `ImportReport`. Pure. |
| `app/tle_dialog.py` (new) | The Import satellites (TLE) modal, with a background fetch thread. |
| `render/renderer.py` | `render(..., prediction=None)` draws the path segments. |
| `scenarios/leo_to_geo.toml` (new), README, CONTRIBUTING, roadmap | Example and docs. |

---

### Task 1: Propulsion math and engine/node fields on Body

**Files:**
- Create: `src/spacesim/core/propulsion.py`, `tests/core/test_propulsion.py`
- Modify: `src/spacesim/core/bodies.py`, `tests/core/test_world.py` (or the existing body tests)

**Interfaces:**
- Produces, in `propulsion.py`:
  - `G0 = 9.80665`
  - `@dataclass Engine(isp: float, propellant: float)`. Its `__post_init__` raises `ValueError` unless isp is finite and > 0, and propellant is finite and ≥ 0.
  - `@dataclass(frozen=True) Maneuver(time: float, prograde: float = 0.0, normal: float = 0.0, radial: float = 0.0)`. It raises `ValueError` on any non-finite field and has the property `dv: float` (the vector norm).
  - `delta_v_remaining(mass: float, engine: Engine | None) -> float`: `isp*G0*ln(m/(m-propellant))`, and 0.0 for no engine or no propellant.
  - `mass_after(mass: float, isp: float, dv: float) -> float`: `m*exp(-dv/(isp*G0))`.
  - `burn_frame(r_rel: np.ndarray, v_rel: np.ndarray) -> tuple[np.ndarray, bool]`: a 3×3 array whose rows are (prograde, normal, radial) unit vectors, plus `degenerate`.
- Produces, on `Body`:
  - `engine: Engine | None = None`
  - `maneuvers: list[Maneuver] = field(default_factory=list)`, kept sorted by time.
  - `__post_init__` raises `ValueError(f"body '{name}': only satellites and asteroids can have an engine")` for other kinds, and `ValueError(f"body '{name}': propellant must be less than the body's mass")` when `propellant >= mass`.

- [ ] **Step 1: Write the failing tests** in `tests/core/test_propulsion.py`:
  - `test_delta_v_remaining_matches_rocket_equation`: mass 1000, `Engine(320, 500)` gives `320*9.80665*log(2)` (rel 1e-12).
  - `test_delta_v_zero_without_engine_or_propellant`
  - `test_engine_rejects_bad_values`, parametrised: isp 0, -1 and nan; propellant -1 and inf. Each raises `ValueError`.
  - `test_maneuver_rejects_non_finite`
  - `test_burn_frame_circular`: r = (7e6, 0, 0), v = (0, 7.5e3, 0) gives rows (0,1,0), (0,0,1), (1,0,0), not degenerate.
  - `test_burn_frame_is_right_handed`: for a random r, v, det == +1 and the rows are orthonormal (atol 1e-12).
  - `test_burn_frame_zero_velocity_falls_back`: v = 0 gives prograde = r̂ and degenerate True.
  - `test_burn_frame_parallel_r_v_falls_back`: r ∥ v ∥ ẑ gives orthonormal rows and degenerate True. Here r × ẑ = 0, so it uses r × x̂.
  - Body tests: `test_engine_only_on_test_particles` (a planet with an engine raises) and `test_propellant_must_be_below_mass`.
- [ ] **Step 2: Run** `pytest tests/core/test_propulsion.py -v`. It should FAIL with ModuleNotFoundError.
- [ ] **Step 3: Implement.**
  - Degeneracy thresholds: `|v_rel| < 1e-6` m/s means prograde = r̂. `|r × v| < 1e-9·|r||v|` means normal = normalize(r × ẑ), or normalize(r × x̂) if that is also ~0.
  - Radial is always prograde × normal.
  - `bodies.py` imports from `propulsion` only, to avoid an import cycle.
- [ ] **Step 4: Run** `pytest -q -m "not gl"`. Everything should PASS.
- [ ] **Step 5: Commit** with `feat(core): engines, manoeuvre nodes and the burn frame`.

---

### Task 2: Events and applying a burn

**Files:**
- Create: `src/spacesim/core/events.py`, `src/spacesim/core/maneuvers.py`, `tests/core/test_maneuvers.py`
- Modify: `src/spacesim/core/collisions.py`, `src/spacesim/core/simulation.py` (the `events` type only), `src/spacesim/app/commands.py`, `src/spacesim/app/panels.py`, `tests/app/test_commands.py`

**Interfaces:**
- Consumes `Engine`, `Maneuver`, `burn_frame`, `delta_v_remaining` and `mass_after` (Task 1), and `find_primary` (core.hierarchy).
- Produces, in `events.py`:
  - `class Event(Protocol)` with `time: float` and `text: str` (a property).
  - `@dataclass(frozen=True) Notice(time: float, text: str)`.
- `CollisionEvent` gains `text` = `f"{absorbed_name} collided with {absorber_name}"`.
- Produces, in `maneuvers.py`:
  - `@dataclass(frozen=True) BurnEvent(time, body_id, body_name, wanted: float, applied: float, cut_short: bool, fallback_frame: bool)` with this `text`:
    - normal: `f"{body_name}: burn {applied:.1f} m/s"`
    - when cut short: `f"{body_name}: burn cut short: out of propellant ({applied:.1f} of {wanted:.1f} m/s)"`
    - when `fallback_frame`, append `" (direction undefined, used a fallback frame)"`.
  - `apply_burn(world: World, body_id: int, prograde: float, normal: float, radial: float) -> BurnEvent`.
    - Frame: relative to `find_primary`, or to absolute r, v when there is none.
    - When it exceeds `delta_v_remaining`, scale the burn down to it.
    - Apply with `world.shift_family(body_id, np.zeros(3), dv_vec)`.
    - Reduce `engine.propellant` and set the mass with `world.set_mass(body_id, mass_after(...))`. Propellant is clamped ≥ 0.
  - `schedule(body: Body, m: Maneuver) -> int`: insert sorted by time, placing equal times after existing ones, and return the index.
- `Simulation.events: list[Event]`.
- In the app:
  - `commands.event_text(e) -> str` returns `e.text`.
  - `sync_after_world_change` follows absorptions only for `CollisionEvent`s.
  - The empty Events panel reads `"No events yet."`.

- [ ] **Step 1: Write the failing tests** in `tests/core/test_maneuvers.py`. Use a fixture world with Earth (`M_EARTH`, `R_EARTH`) and a 1000 kg satellite with `Engine(300, 400)` on a 7000 km circular equatorial orbit.
  - `test_prograde_burn_adds_speed_along_velocity`: 100 m/s prograde raises |v_rel| by 100 (atol 1e-6), and the position is unchanged.
  - `test_burn_consumes_propellant_by_rocket_equation`: mass after = `1000*exp(-100/(300*G0))`, and propellant drops by the same amount.
  - `test_burn_cut_short_when_out_of_propellant`: wanted 10 km/s gives applied == `delta_v_remaining` before the burn, cut_short True, propellant 0 (atol 1e-9), and the text contains "burn cut short: out of propellant".
  - `test_zero_propellant_burn_applies_nothing`
  - `test_burn_without_engine_applies_nothing`
  - `test_burn_moves_children_too`: give the satellite a child body, and its relative state is unchanged.
  - `test_schedule_keeps_time_order`: times 30, 10, 20, 10 give the order 10, 10, 20, 30, with the second 10 inserted after the first.
- [ ] **Step 2: Write the failing app test** `test_event_text_uses_event_text`, which shows a collision and a `Notice` through `commands.event_text`.
- [ ] **Step 3: Run** `pytest tests/core/test_maneuvers.py tests/app/test_commands.py -v`. It should FAIL.
- [ ] **Step 4: Implement.** `maneuvers.py` imports `hierarchy`, `world` and `propulsion`. `simulation.py` imports `events` for the type only.
- [ ] **Step 5: Run** `pytest -q -m "not gl"` and `ruff check .`. Both should PASS.
- [ ] **Step 6: Commit** with `feat(core): burns, burn events and a general event type`.

---

### Task 3: Scenario keys and World.copy

**Files:**
- Modify: `src/spacesim/core/scenario.py`, `src/spacesim/core/world.py`, `tests/core/test_scenario.py`, `tests/core/test_world.py`

**Interfaces:**
- Consumes `Engine`, `Maneuver` and `schedule` (Tasks 1–2) and `Notice` (Task 2).
- Produces:
  - The body key `engine = { isp = "320 s", propellant = "500 kg" }`. It is parsed with `parse_quantity` ("s" and "kg"), and unknown sub-keys are a `ScenarioError`.
  - The body array `[[body.maneuver]]` with keys `time` (required), `prograde`, `normal` and `radial` (defaults 0, unit "m/s").
    - `time` is a number or duration (`parse_quantity(.., "s")`) in sim seconds.
    - If `epoch` is set, `time` may also be an ISO-8601 string or a TOML datetime, which becomes `(t - epoch).total_seconds()`.
    - A maneuver without an engine is a `ScenarioError` ("manoeuvre nodes need an engine").
  - Nodes earlier than the loaded `time` are dropped, and `sim.events` gets `Notice(world.time, f"{name}: dropped {n} manoeuvre node(s) already in the past")`.
  - The top key `pause_before_burn` (bool, default false) maps to `Simulation.pause_before_burn`, which Task 4 adds; set the attribute here and default it in `Simulation.__init__`.
  - Saving writes `engine = {isp = <float s>, propellant = <float kg>}` and maneuvers with float seconds and m/s. `pause_before_burn = true` is written only when set.
  - `World.copy(drop: Iterable[int] = ()) -> World` is a deep copy (bodies, engines and node lists are copied; ids, `_next_id` and time are kept), built in one pass without the dropped ids. Children of a dropped body are re-parented as `remove()` does.

- [ ] **Step 1: Write the failing tests.**
  - `test_engine_and_maneuvers_round_trip`: load the text below, run dumps → loads, and get identical engine values and maneuver tuples.
    ```toml
    [[body]]
    name = "Craft"
    kind = "satellite"
    mass = "1000 kg"
    radius = "2 m"
    parent = "Earth"
    orbit = { a = "7000 km", e = 0 }
    engine = { isp = "320 s", propellant = "500 kg" }
    [[body.maneuver]]
    time = "2 h"
    prograde = "100 m/s"
    ```
    This uses an Earth body defined above it in the same text.
  - `test_maneuver_time_as_date_needs_epoch`: with `epoch = "2000-01-01T00:00:00Z"`, a time of `"2000-01-01T01:00:00Z"` gives 3600.0. Without an epoch, it is a `ScenarioError` whose message mentions `epoch`.
  - `test_past_nodes_dropped_with_notice`: with `time = 7200` and a node at "1 h", the node is gone and a `Notice` text mentions "already in the past".
  - `test_engine_on_planet_is_scenario_error`, `test_maneuver_without_engine_is_scenario_error`, `test_bad_isp_is_scenario_error` (isp = "fast"). Each message names the body.
  - `test_pause_before_burn_round_trip`
  - `test_world_copy_is_independent`: change the copy's pos, an engine's propellant and a node list, and the original is unchanged. Ids and time are equal.
  - `test_world_copy_drop_reparents_children`
- [ ] **Step 2: Run** `pytest tests/core/test_scenario.py tests/core/test_world.py -v`. It should FAIL.
- [ ] **Step 3: Implement.** Add `"engine"` and `"maneuver"` to `_BODY_KEYS` and `"pause_before_burn"` to `_TOP_KEYS`.
- [ ] **Step 4: Run** `pytest -q -m "not gl"`. It should PASS.
- [ ] **Step 5: Commit** with `feat(core): engines and manoeuvre nodes in scenarios; World.copy`.

---

### Task 4: Exact node execution in Simulation

**Files:**
- Modify: `src/spacesim/core/simulation.py`, `src/spacesim/app/session.py`, `src/spacesim/app/panels.py` (Settings modal), `tests/core/test_simulation.py`, `tests/app/test_session.py`

**Interfaces:**
- Consumes `apply_burn` and `BurnEvent` (Task 2), and `Body.maneuvers` (Task 1).
- Produces:
  - `Simulation.run_until(t_end: float, max_steps: int, wall_budget: float | None = None, on_step: Callable[[], None] | None = None) -> int`.
    - Steps until `world.time == t_end`, the step cap or the budget, and returns the number of steps.
    - It first fires every node with `time <= world.time`.
    - Before each step it clamps `dt` to `next_node_time - world.time`, which overrides `next_dt`'s minimum-step floor.
    - After a clamped step it sets `world.time` to exactly the node time and fires all nodes due at that time, in list order across bodies, ordered by (time, body row).
    - Each firing pops the node, calls `apply_burn` and appends the `BurnEvent`.
  - `advance()` keeps its signature and contract (warp, `MAX_FRAME_SECONDS`, `warp_limited`, `effective_warp`) and is implemented with `run_until(world.time + want, max_substeps, wall_budget)`.
  - `Simulation.pause_before_burn: bool = False`. When true, `run_until` stops on reaching a node time, before firing, and sets `paused = True`. The next `run_until` fires it first.
  - `Simulation.next_node_time() -> float` returns `inf` when there are no nodes.
  - `session.apply_settings(..., pause_before_burn: bool)`. The Settings modal gains the checkbox "Pause before each burn".

- [ ] **Step 1: Write the failing tests.** Use the Task 2 fixture.
  - `test_node_fires_at_exact_time`: max_dt 10, a node at t = 12.345, `run_until(20, 1000)`. The BurnEvent time is 12.345 exactly, and the state matches a manual `step(10); step(2.345); apply_burn` (atol 1e-6 m).
  - `test_nodes_same_time_fire_once_in_order`: two nodes at t = 5 on two craft and one on the same craft give 3 BurnEvents in order, and none on a second `run_until`.
  - `test_node_at_current_time_fires_without_stalling`: a node at `world.time` fires on the next `run_until`, which still reaches `t_end`.
  - `test_advance_never_steps_past_node`: with warp 1e5, `advance(0.25)` crossing a node fires it exactly at its time.
  - `test_pause_before_burn_stops_then_fires_on_resume`
  - `test_hohmann_transfer_reaches_geo`:
    - Setup: Earth plus a 1000 kg craft with `Engine(320, 800)` on a circular orbit at r1 = 7000 km.
    - Node 1 at t = 60, prograde `dv1 = v1*(sqrt(2*r2/(r1+r2)) - 1)`.
    - Node 2 at t = 60 + T, prograde `dv2 = sqrt(mu/r2)*(1 - sqrt(2*r1/(r1+r2)))`, with `T = pi*sqrt(((r1+r2)/2)**3/mu)` and r2 = 42,164 km.
    - Run to node 2 + 60 s. The osculating a is within 0.5 % of r2 and e < 0.01.
  - `test_existing_advance_contract_unchanged`: the existing advance tests still pass.
  - App test `test_apply_settings_sets_pause_before_burn`.
- [ ] **Step 2: Run** `pytest tests/core/test_simulation.py -v`. It should FAIL.
- [ ] **Step 3: Implement.** The loop guard: a step of length 0 is never taken. If the clamped gap is ≤ 1e-9·max(1, |t|), fire instead of stepping.
- [ ] **Step 4: Run** `pytest -q -m "not gl"` and `ruff check .`. Both should PASS.
- [ ] **Step 5: Commit** with `feat(core): manoeuvre nodes fire exactly on time`.

---

### Task 5: Node placement and budget helpers

**Files:**
- Modify: `src/spacesim/core/kepler.py`, `src/spacesim/core/maneuvers.py`, `tests/core/test_kepler.py`, `tests/core/test_maneuvers.py`

**Interfaces:**
- Produces:
  - `kepler.time_to_true_anomaly(el: OrbitalElements, mu: float, nu_target: float) -> float`: the smallest positive time from `el.nu` to `nu_target` on an elliptic orbit (via mean anomaly). It raises `ValueError` for open orbits.
  - `class NodeAt(StrEnum)`: `PERIAPSIS = "Next periapsis"`, `APOAPSIS = "Next apoapsis"`, `ASCENDING = "Ascending node"`, `DESCENDING = "Descending node"`, `IN = "In..."`.
  - `node_time(world, body_id, at: NodeAt, duration: float = 0.0) -> float`: the absolute sim time. `IN` gives `world.time + duration`. It raises `ValueError` with these messages:
    - `"no primary to measure the orbit against"`
    - `"orbit is open"` (APOAPSIS on an open orbit, or any non-IN choice on an open orbit)
    - `"orbit is equatorial"` (AN/DN when i < 1e-3 rad or i > π − 1e-3)
    - `"duration must be > 0"`
  - Target true anomalies: periapsis 0, apoapsis π, ascending node `−argp`, descending node `π − argp`, all wrapped.
  - `planned_delta_v(body: Body) -> float`: the sum of `m.dv` over its nodes.

- [ ] **Step 1: Write the failing tests.**
  - `test_time_to_periapsis_from_apoapsis_is_half_period`
  - `test_time_to_true_anomaly_is_positive_and_below_period`
  - `test_node_time_next_apoapsis`: on an e = 0.2 orbit, propagating there in a Simulation gives an osculating ν ≈ π (atol 1e-3).
  - `test_node_time_ascending_node`: on an i = 30° orbit, the craft's z relative to Earth is ≈ 0 at that time and vz > 0.
  - `test_node_time_errors`, parametrised over the four messages.
  - `test_planned_delta_v_sums_nodes`
- [ ] **Step 2: Run** the tests. They should FAIL. **Step 3: Implement.** **Step 4: Run** `pytest -q -m "not gl"`. It should PASS.
- [ ] **Step 5: Commit** with `feat(core): place nodes at apsides and orbital nodes`.

---

### Task 6: Inspector ▸ Engine section

**Files:**
- Create: `src/spacesim/app/engine_panel.py`
- Modify: `src/spacesim/app/commands.py`, `src/spacesim/app/format.py`, `src/spacesim/app/state.py`, `src/spacesim/app/panels.py` (call the section from `inspector_panel`), `tests/app/test_commands.py`, `tests/app/test_format.py`

**Interfaces:**
- Consumes Tasks 1–5.
- Produces, in `commands.py` (each marks the scenario dirty and calls `world.invalidate()` where it edits Body fields):
  - `set_engine(state, body_id, isp, propellant)`: raises `ValueError` with a field-named message.
  - `remove_engine(state, body_id)`: also clears the nodes.
  - `burn_now(state, body_id, prograde, normal, radial) -> BurnEvent`: appends to `sim.events`.
  - `add_node(state, body_id, at: NodeAt, duration: float = 0.0) -> int`
  - `set_node_dv(state, body_id, index, prograde, normal, radial)`
  - `remove_node(state, body_id, index)`
- Produces `format.format_countdown(seconds: float) -> str` = `"T-" + format_duration(seconds)`, or `"T+" + format_duration(-seconds)` for times in the past.
- Produces `AppState.burn_draft: tuple[float, float, float] = (0.0, 0.0, 0.0)`, the Burn now fields, which Task 8 also uses.
- UI (in `engine_panel.py`; the section is shown only for satellites and asteroids):
  - **No engine:** an "Add engine" button. It defaults to Isp 300 s and propellant `0.25 * mass`.
  - **With an engine:**
    - Typed Isp and Propellant fields.
    - "Delta-v remaining", "Delta-v planned" and "Delta-v after plan". "Delta-v planned" is drawn in `ERROR_COLOR` when planned > remaining.
    - Three Burn now fields (Prograde, Normal, Radial) and a **Burn now** button.
    - "Add node" (a combo over `NodeAt`, plus a duration field for "In...", defaulting to "10 min"). Disabled choices show the `ValueError` message as a tooltip.
    - Per node: `format_countdown(node.time - world.time)`, three Δv typed fields with buttons "-10", "-1", "+1", "+10" (m/s), its |Δv|, and Remove.
    - "Remove engine".

- [ ] **Step 1: Write the failing tests.**
  - `test_set_engine_validates`: isp "nan", propellant ≥ mass and negative propellant each raise, and nothing changes.
  - `test_burn_now_logs_event_and_marks_dirty`
  - `test_add_node_sorted_and_dirty`
  - `test_set_node_dv_keeps_time`
  - `test_remove_engine_clears_nodes`
  - `test_engine_commands_reject_massive_bodies`
  - `test_reset_restores_propellant_and_nodes`: burn, add a node, then `session.reset_to_start`; the propellant and node list equal the snapshot's (§9.2).
  - `test_format_countdown`: 720 gives "T-00:12:00", and -5 gives "T+00:00:05".
- [ ] **Step 2: Run** the tests. They should FAIL. **Step 3: Implement.** Draw code calls only the commands, and a field's errors stay next to that field (as in 3A's widgets).
- [ ] **Step 4: Run** `pytest -q -m "not gl"`, then `spacesim --frames 120`. Both should exit 0.
- [ ] **Step 5: Commit** with `feat(app): Inspector engine section with burns, nodes and Δv budget`.

---

### Task 7: Predictor

**Files:**
- Create: `src/spacesim/core/prediction.py`, `tests/core/test_prediction.py`

**Interfaces:**
- Consumes `World.copy(drop=…)` (Task 3), `Simulation.run_until` (Task 4), `Maneuver` and `schedule` (Tasks 1–2), and `osculating_elements` / `soi_radius` (core.hierarchy).
- Produces:
  - Constants: `MAX_PREDICTION_STEPS = 20_000`, `HORIZON_PERIODS = 1.5`, `OPEN_HORIZON = 30 * DAY`.
  - `class MarkerKind(StrEnum)`: NODE, PERIAPSIS, APOAPSIS, ENCOUNTER, IMPACT.
  - `@dataclass(frozen=True) Marker(kind: MarkerKind, time: float, offset: np.ndarray, body_name: str = "")`.
  - `@dataclass(frozen=True) BurnRecord(time: float, applied: float, cut_short: bool, primary_name: str, primary_radius: float, periapsis: float | None, apoapsis: float | None)`. Periapsis and apoapsis are radii in m from the primary's centre at the moment just after the burn; `apoapsis` is None when the orbit is open.
  - `@dataclass PredictedPath` with:
    - `craft_id`, `reference_id`
    - `times: list[float]`, `offsets: list[np.ndarray]`, `segment: list[int]`
    - `markers: list[Marker]`, `burns: list[BurnRecord]`
    - `done: bool`
  - `class Predictor`:
    - `__init__(self, sim: Simulation, craft_id: int, extra: Sequence[Maneuver] = ())`.
      - Copies the world, dropping every test particle except the craft.
      - Schedules `extra` on the craft's copy.
      - Builds a `Simulation` with the live sim's `softening` and `eta`, `pause_before_burn=False`, and `max_dt = max(sim.max_dt, horizon_guess / (MAX_PREDICTION_STEPS / 2))`.
      - `reference_id` is `find_primary` of the craft at the start.
    - `advance(self, wall_budget: float) -> bool`: runs `run_until` with `on_step` sampling `(time, craft_pos − reference_pos, burns_so_far)`. It returns `done`.
    - `path: PredictedPath`
  - Horizon:
    - With nodes: `t_last + HORIZON_PERIODS * period_after_last_burn`, measured when the last burn fires.
    - Without nodes: `now + HORIZON_PERIODS * period_now`.
    - `OPEN_HORIZON` replaces the period term for open orbits. The step cap still applies.
  - Markers:
    - NODE at each burn.
    - Per segment, a PERIAPSIS or APOAPSIS at each interior local minimum or maximum of `|offset|`, never at a segment's end samples.
    - ENCOUNTER when the smallest finite-SOI massive body containing the craft changes to a body other than the reference. This is vectorised with NumPy over the massive rows only.
    - IMPACT when the craft vanishes from the copy, with the absorber's name from the CollisionEvent. Then `done`.
  - When the reference body vanishes, `done` with no further samples.

- [ ] **Step 1: Write the failing tests.**
  - `test_prediction_matches_live_simulation`: one node in 10 min. After the predictor finishes, the sample at node + 30 min matches a live sim run to the same time (atol 1 km). Use `sim.max_dt` small enough that both use the same dt.
  - `test_prediction_periapsis_apoapsis_markers`: on an e = 0.3, a = 10,000 km orbit with no nodes, the marker distances are a(1−e) and a(1+e) (rel 1e-3).
  - `test_prediction_records_burn_orbit`: a prograde burn's `BurnRecord.apoapsis` exceeds the pre-burn apoapsis.
  - `test_prediction_ends_with_impact_marker`: a retrograde burn that drops the periapsis below the surface gives a final marker IMPACT with body_name "Earth", and `done`.
  - `test_prediction_marks_moon_encounter`: Earth–Moon (masses from units; Moon at 384,400 km) with a craft on a trans-lunar trajectory (a node with prograde Δv ≈ 3.15 km/s from a 200 km parking orbit, timed so the apoapsis meets the Moon). An ENCOUNTER marker with "Moon" appears. If the hand-timing is brittle, it's acceptable to start the craft just outside the Moon's SOI heading inward.
  - `test_predictor_copy_excludes_other_test_particles`: with 50 extra satellites, the copy holds only the massive bodies plus the craft.
  - `test_advance_respects_wall_budget`: `advance(0.004)` on a long horizon returns False, and the elapsed time is < 0.004 + 5 ms.
  - `test_live_world_untouched`: running a prediction leaves the live world's pos, time, propellant and nodes identical.
- [ ] **Step 2: Run** `pytest tests/core/test_prediction.py -v`. It should FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `pytest -q -m "not gl"` and `ruff check .`. Both should PASS.
- [ ] **Step 5: Commit** with `feat(core): incremental trajectory predictor`.

---

### Task 8: Predicted trajectory in the app and renderer

**Files:**
- Create: `src/spacesim/app/prediction_view.py`, `tests/app/test_prediction_view.py`, `tests/render/test_prediction_render.py` (gl)
- Modify: `src/spacesim/app/state.py`, `src/spacesim/app/main.py`, `src/spacesim/app/viewport.py`, `src/spacesim/app/engine_panel.py`, `src/spacesim/render/renderer.py`

**Interfaces:**
- Consumes `Predictor` and `PredictedPath` (Task 7), and `AppState.burn_draft` (Task 6).
- Produces:
  - `AppState.prediction: Predictor | None = None`, `prediction_key: tuple | None = None`, `prediction_started: float = 0.0`.
  - `prediction_view.PREDICTION_SLICE = 0.004`, `PREDICTION_REFRESH = 2.0` (s, real time).
  - `update_prediction(state, now: float, slice_s: float = PREDICTION_SLICE) -> None`:
    - Predicts for the selected body when it has an engine and either nodes or a non-zero `burn_draft`. The draft becomes an extra `Maneuver` at `world.time`.
    - The key is (selected_id, node tuples, burn_draft).
    - It restarts when the key changes, or when the prediction is done, `now − prediction_started ≥ PREDICTION_REFRESH` and `world.time` has moved since the start.
    - It clears the prediction when the craft is gone or no longer qualifies.
    - Otherwise it advances one slice.
  - `prediction_markers(state, w, h) -> list[tuple[str, float, float]]` gives on-screen labels:
    - NODE: `f"Node {k}  {format_countdown(t - now)}"`
    - PERIAPSIS: `f"Pe {format_distance(r - R)}"`
    - APOAPSIS: `f"Ap {format_distance(r - R)}"`, where R is the reference radius.
    - ENCOUNTER: `f"{name} encounter in {format_duration(t - now)}"`
    - IMPACT: `f"Impact with {name} in {format_duration(t - now)}"`
    - The markers are projected like `label_positions`.
  - `Renderer.render(..., prediction: PredictedPath | None = None)` draws one LINE_STRIP per segment around the reference body's current position, coloured `PHASE_COLORS[min(seg, len-1)]`.
    - `PHASE_COLORS = ((0.75, 0.75, 0.75, 0.8), (1.0, 0.6, 0.15, 0.9), (0.25, 0.8, 1.0, 0.9), (0.9, 0.35, 0.9, 0.9))`
    - It skips drawing if the reference body is gone. It is drawn even when Orbits is off.
  - The Engine section shows each node's resulting "Pe ... / Ap ..." altitudes from `path.burns` once computed, and "computing..." before that.
  - `main.per_frame` calls `update_prediction(state, time.perf_counter())` after `sync_after_world_change`.

- [ ] **Step 1: Write the failing tests.**
  - `test_no_prediction_without_engine_or_plan`
  - `test_prediction_starts_for_selected_craft_with_node`
  - `test_draft_burn_starts_prediction`
  - `test_prediction_restarts_when_nodes_change`
  - `test_prediction_dropped_when_craft_removed`
  - `test_prediction_dropped_when_selection_changes`
  - `test_update_prediction_respects_slice`: elapsed < slice + 5 ms.
  - `test_markers_have_expected_labels`: a finished prediction on the Task 7 e = 0.3 setup yields labels starting "Pe " and "Ap ".
  - GL test `test_prediction_drawn_in_phase_colours`: render a short path with two segments and find pixels of `PHASE_COLORS[0]` and `[1]` (tolerance 0.1).
- [ ] **Step 2: Run** the tests. They should FAIL.
- [ ] **Step 3: Implement.** Draw the marker labels with the viewport's label code path, and keep them even when Labels is off, since they are part of the plan.
- [ ] **Step 4: Run** `pytest -q` (with GL) and `spacesim --frames 120`. Both should PASS / exit 0.
- [ ] **Step 5: Commit** with `feat: draw the predicted trajectory with node, apsis and encounter markers`.

---

### Task 9: TLE parsing and SGP4 states

**Files:**
- Create: `src/spacesim/core/tle.py`, `tests/core/test_tle.py`
- Modify: `pyproject.toml` (add `"sgp4>=2.23"`; remove the `tle` extra)

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) TleRecord(name: str, line1: str, line2: str)` with property `norad_id: int`.
  - `class TleError(ValueError)`.
  - `parse_tle_text(text: str) -> tuple[list[TleRecord], list[str]]`.
    - Accepts 2- and 3-line sets, many at once, with CRLF, blank lines and trailing spaces.
    - A 2-line set is named `f"NORAD {id}"`.
    - Each bad set gives one error string starting `f"line {n}: "`, and parsing resumes at the next line starting `"1 "`.
    - Checks per set: line 1 starts with "1 " and line 2 with "2 "; both are ≥ 69 characters; the mod-10 checksums match (digits plus 1 per '-'); the catalogue numbers match.
  - `tle_epoch(rec) -> datetime` (UTC).
  - `tle_state(rec, when: datetime) -> tuple[np.ndarray, np.ndarray]`: TEME position (m) and velocity (m/s) via `sgp4.api.Satrec.twoline2rv` and `sgp4(jd, fr)`. A non-zero error code raises `TleError(f"{rec.name}: {SGP4_ERRORS[code]}")`.
  - `OBLIQUITY_J2000 = 23.439 * DEG`.
  - `equatorial_to_ecliptic(v: np.ndarray) -> np.ndarray`: a rotation about x, so (0, 0, 1) becomes (0, sin ε, cos ε).

- [ ] **Step 1: Write the failing tests.** Use this fixture, the classic ISS set with valid checksums:
  ```
  ISS (ZARYA)
  1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927
  2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537
  ```
  - `test_parse_three_line_set`: the name and `norad_id == 25544`.
  - `test_parse_two_line_sets_many_at_once`: two sets give names "NORAD …".
  - `test_bad_checksum_reported_and_others_kept`: corrupt one digit of a set placed between two good copies. That gives 2 records and 1 error starting "line ".
  - `test_truncated_and_mismatched_ids_reported`
  - `test_garbage_text_gives_errors_not_exceptions`: random bytes decoded with "replace" and an empty string. Neither raises.
  - `test_tle_epoch`: 2008-09-20 12:25:40 UTC, within 1 s.
  - `test_tle_state_at_epoch_is_low_earth_orbit`: 6.6e6 < |r| < 6.8e6 m and 7.6e3 < |v| < 7.8e3 m/s.
  - `test_decayed_propagation_raises_tle_error`: propagate 20 years ahead, which raises `TleError`. If sgp4 instead returns a finite state for this set, use a high-drag set or monkeypatch `Satrec.sgp4` to return error 6, and assert the message.
  - `test_equatorial_to_ecliptic_rotates_pole`
- [ ] **Step 2:** `pip install -e .` (to pick up sgp4), then run `pytest tests/core/test_tle.py -v`. It should FAIL.
- [ ] **Step 3: Implement.** **Step 4: Run** `pytest -q -m "not gl"`. It should PASS.
- [ ] **Step 5: Commit** with `feat(core): TLE parsing and SGP4 states`.

---

### Task 10: Import satellites (TLE) dialog

**Files:**
- Create: `src/spacesim/app/tle_import.py`, `src/spacesim/app/tle_dialog.py`, `tests/app/test_tle_import.py`
- Modify: `src/spacesim/app/panels.py` (File menu item), `src/spacesim/app/main.py` (draw the dialog)

**Interfaces:**
- Consumes `core.tle` (Task 9), `session.unique_name`, and `add_body.KIND_DEFAULTS[BodyKind.SATELLITE]`.
- Produces, in `tle_import.py`:
  - `CELESTRAK_GROUPS = {"Space stations": "stations", "GPS": "gps-ops", "Geostationary": "geo", "Weather": "weather"}`
  - `MAX_IMPORT = 1000`
  - `celestrak_url(norad_id: int | None = None, group: str | None = None) -> str`: `"https://celestrak.org/NORAD/elements/gp.php?CATNR=<id>&FORMAT=tle"` or `"…?GROUP=<group>&FORMAT=tle"`. Exactly one argument is allowed, otherwise `ValueError`.
  - `class FetchError(Exception)` and `fetch_text(url, timeout: float = 10.0, opener=urllib.request.urlopen) -> str`.
    - The User-Agent is `"SpaceSim"`.
    - Connection, timeout and HTTP errors raise `FetchError(f"Could not reach CelesTrak: {reason}")`.
    - A body containing "No GP data found" raises `FetchError("CelesTrak has no satellites for that query")`.
  - `default_parent(world) -> int | None`: Earth by name, else the first planet, else None.
  - `@dataclass ImportReport(added: list[int], errors: list[str], skipped: int, epoch_set: bool)`.
  - `import_records(state, records, parent_id) -> ImportReport`:
    - If `state.scenario.epoch` is None, set it to `tle_epoch(records[0]) − world.time` and set `epoch_set`.
    - Then `when = epoch + world.time`.
    - Each record's TEME state is rotated by `equatorial_to_ecliptic` when `scenario.frame == "ecliptic"` and added relative to the parent as a SATELLITE with the satellite kind defaults and a unique name.
    - Records past `MAX_IMPORT` are counted in `skipped`, and per-record `TleError`s go to `errors`.
    - Marks the scenario dirty and takes no snapshot.
- Dialog: File ▸ "Import satellites (TLE)..." opens a modal with three tabs:
  - **Paste**: a multiline text field.
  - **File**: `pfd.open_file` with `.tle` / `.txt` filters. Files over 5 MB are refused with a message, and the file is read as UTF-8 with `errors="replace"`.
  - **CelesTrak**: a NORAD ID field or a group combo, and a Fetch button. The fetch runs on a `threading.Thread`, and the result or `FetchError` lands in module state. It shows "Fetching..." and never blocks a frame.
- The modal also has:
  - a live "N satellites ready, M problems" line, with the problems listed;
  - a parent combo over planets, preset by `default_parent`;
  - the note "Imported satellites follow plain gravity (no drag or J2), so they drift from their real positions over days.";
  - when there is no epoch, the note "This scenario has no date yet. Importing sets it so that now is the first satellite's TLE epoch.";
  - an Import button, disabled with 0 ready or no parent;
  - a warning when more than 1,000 are ready: "Only the first 1,000 will be imported".

- [ ] **Step 1: Write the failing tests.** No network; inject a fake `opener`.
  - `test_celestrak_url_forms`, `test_celestrak_url_needs_exactly_one`
  - `test_fetch_text_returns_body`
  - `test_fetch_text_offline_is_readable_error`: the opener raises `URLError("no route")`.
  - `test_fetch_text_http_error`
  - `test_fetch_text_no_gp_data`
  - `test_import_adds_satellites_around_earth`: earth_moon plus the ISS fixture. The new body is a SATELLITE with parent Earth, 6.6e6 < |r − r_earth| < 6.8e6, the scenario is dirty and `epoch_set` is True.
  - `test_import_keeps_existing_epoch`
  - `test_import_ecliptic_rotates`: the same TLE into an ecliptic copy gives the relative position rotated by ε.
  - `test_import_caps_at_max`: monkeypatch `MAX_IMPORT = 2` with 3 records gives `skipped == 1`.
  - `test_import_unique_names`: importing the ISS twice gives "ISS (ZARYA)" and a unique second name.
  - `test_default_parent_prefers_earth_then_planet_then_none`
- [ ] **Step 2: Run** the tests. They should FAIL. **Step 3: Implement.**
- [ ] **Step 4: Run** `pytest -q -m "not gl"` and `spacesim --frames 120`. Both should PASS / exit 0.
- [ ] **Step 5: Commit** with `feat(app): import satellites from TLE text, files or CelesTrak`.

---

### Task 11: Example scenario and docs

**Files:**
- Create: `scenarios/leo_to_geo.toml`, `docs/spaceflight.png`
- Modify: `README.md`, `CONTRIBUTING.md`, `docs/superpowers/specs/2026-12-16-spacesim-v2-design.md` (roadmap), `tests/core/test_scenario.py`

**Interfaces:**
- `leo_to_geo.toml`:
  - Earth (textured as in `earth_moon.toml`), plus "Transfer Stage": a satellite with mass 1000 kg and `engine = { isp = "320 s", propellant = "800 kg" }` on a 7000 km circular orbit.
  - Two `[[body.maneuver]]` nodes: the Task 4 Hohmann burns, rounded to 0.1 m/s, at 10 min and 10 min + the transfer time.
  - `start_paused = true`, and a `description` that says to select the stage to see its plan.

- [ ] **Step 1: Write the failing test** `test_bundled_leo_to_geo_reaches_geo`. Load the file, `run_until` past node 2 + 60 s, and check a within 1 % of 42,164 km and e < 0.02.
- [ ] **Step 2:** Run it. It should FAIL (missing file). **Step 3:** Write the scenario, then run the test. It should PASS.
- [ ] **Step 4: README.**
  - Add a "Spaceflight" section covering engines, Burn now, nodes and their placements, the Δv budget colours, the predicted path and its markers, "Pause before each burn", and TLE import (sources, the drift caveat, the 1,000 cap, epoch setting).
  - Document the scenario keys `engine`, `[[body.maneuver]]` (time formats) and `pause_before_burn`.
  - Rename the Events panel's empty text in any docs that quote it.
- [ ] **Step 5: Roadmap.**
  - Mark Phase 3 (3A and 3B) done.
  - Phase 4 lists drag/J2 for imported satellites.
- [ ] **Step 6: Screenshot.** Capture `docs/spaceflight.png` (< 500 KB) of `leo_to_geo` with the stage selected and its predicted path drawn.
  - Use a throwaway script with ≤ 300 frames and no input. Select programmatically, call `final_app_window_screenshot()` after `run` returns, and never commit the script.
  - Link it from the README.
- [ ] **Step 7:** Run `pytest -q` and `ruff check .`. Both should PASS.
- [ ] **Step 8: Commit** with `docs: Phase 3B spaceflight, LEO-to-GEO example, roadmap`.
