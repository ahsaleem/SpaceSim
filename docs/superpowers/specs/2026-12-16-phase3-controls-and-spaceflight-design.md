# Phase 3: Friendly Controls and Spaceflight — Design

Status: draft for owner approval
Builds on: `2026-12-16-spacesim-v2-design.md` (architecture, units, rules: still binding)

## 1. Intent

Phase 2 gave SpaceSim v2 a much better engine and renderer than v1, but its controls feel like a
developer tool: six raw text boxes to make an orbit, no lighting controls, focus only by
double-click, time controls tucked in a small panel. The owner wants v1's friendlier controls
back, improved, and then the Phase 3 spaceflight features (burns, manoeuvre planning, real
satellites from TLEs).

The two halves ship as one phase because they share their centre piece: the **orbit editor**
(number boxes with sensible limits plus a clickable 2D preview) is used to add bodies, to edit
orbits, and to show what a planned burn will do.

**Success looks like:** someone who has never seen the code can open the app, add a planet around
the Sun and a moon around it, give a satellite an elliptical orbit by dragging on a 2D diagram,
retint the sunlight, jump focus between bodies from a dropdown, plan a transfer burn and watch
the predicted path before it happens, and import the ISS from its TLE.

## 2. Decisions the owner made

- **Orbit editing style: option A.** Bounded number boxes (km and degrees, with limits that stop
  an orbit dipping inside its parent) plus a clickable/draggable 2D orbit preview, as in v1.
- **Option C (drag orbits directly in the 3D view) comes later**, in the Polish phase; this phase
  must not block it (keep the orbit-editor state separate from its widgets so 3D handles can
  drive the same state later).
- **The friendly-controls work is part of Phase 3** and is built first; spaceflight follows.
- Phase 3's spaceflight scope is as in the v2 spec: impulsive burns, manoeuvre nodes with a
  predicted-trajectory preview, a delta-v budget, TLE import.

## 3. Goals, non-goals, anti-goals

**Goals**

1. A shared orbit editor (A1) used by Add body, the Inspector, and burn previews.
2. Add any kind of body freely, with sensible defaults per kind (A2).
3. A Bodies menu and scene-tree right-click menu listing every body with Focus / Edit / Remove (A3).
4. A Focus dropdown (A4).
5. Time controls in a toolbar and a Simulation menu, Reset to start, simulation settings (A5).
6. New simulation, and "unsaved changes" prompts (A6).
7. Lighting and rendering controls (A7).
8. A friendlier Inspector: readable units, appearance, day length (A8).
9. Spacecraft engines, instant burns, manoeuvre nodes, predicted trajectory, delta-v budget (B1–B6).
10. TLE import: paste, file, or fetch from CelesTrak (B7).

**Non-goals (this phase)**

- Dragging orbits or manoeuvre nodes in the 3D view (option C: Polish phase).
- Finite/continuous burns, attitude, 3D satellite models (v1's rotation X/Y/Z fields are dropped:
  satellites are drawn as spheres, attitude has no visible effect).
- Atmospheric drag, J2 oblateness (already Polish phase), launches from a surface.
- Satellites orbiting satellites from the UI (v1 allowed it; v2 requires a massive parent, a
  Phase 2 ruling that stays; scenario files can still do it).

**Anti-goals (a failure even if it works)**

- Friendly controls that make exact entry slower: every slider/handle also has a typed field
  that accepts units ("400 km", "0.3 AU", "28.5 deg").
- A trajectory preview that stutters the frame rate (budget: < 4 ms of a frame; see B5).
- Network access the user didn't ask for: CelesTrak is contacted only when they press Fetch.

## 4. Constraints

- Architecture rules from the v2 spec hold: `core` never imports `render`/`app`; `render` never
  imports `imgui_bundle`; app logic lives in pure, unit-tested `commands.py`-style functions over
  `AppState`; after hand edits of `world.pos/vel` or `Body` fields call `world.invalidate()`.
- SI units internally; units appear only in the UI and scenario files.
- New runtime dependency only `sgp4`, as an optional extra `[tle]`; the app greys out TLE import
  with the hint `pip install -e ".[tle]"` when it's missing.
- Scenario files stay backward compatible: every new key is optional.
- GUI tests stay headless: widget state lives in plain dataclasses tested without imgui.

## 5. Approaches considered (orbit editing)

| | Approach | Trade-off | Outcome |
|---|---|---|---|
| A | v1-style bounded boxes + clickable 2D preview | Familiar and precise; eccentricity is still an abstract number, softened by live periapsis/apoapsis readouts | **Chosen** |
| B | Type low point / high point altitudes, raw numbers under "Advanced" | Most intuitive for numbers, less visual | Not chosen; its readouts (periapsis/apoapsis altitude) are folded into A |
| C | Drag handles on the orbit in the 3D view | Most intuitive, most work, imprecise alone | Later (Polish phase) |

## 6. Design — Part A: Friendly controls

### A1. Orbit editor (shared)

A single editor component: an `OrbitDraft` dataclass in `app/` (pure, tested) plus an imgui
widget that draws it. The draft holds the six elements relative to a chosen parent, in SI.

Fields (typed with units, plus +/- step buttons):

| Field | Shown as | Limits |
|---|---|---|
| Semi-major axis | km (AU when > 0.01 AU) | ≥ parent radius / (1 − e) |
| Eccentricity | 0.000 | 0 to min(0.99, 1 − parent radius / a) |
| Inclination | deg | 0–180 |
| Longitude of ascending node | deg | 0–360 (wraps) |
| Argument of periapsis | deg | 0–360 (wraps) |
| Position on orbit (true anomaly) | deg | 0–360 (wraps) |

- Limits are coupled as in v1: changing e moves the minimum a, changing a moves the maximum e.
  Out-of-range typed values are clamped and the field flashes, never rejected silently.
- The editor only makes closed orbits (e < 1). Hyperbolic orbits stay possible via scenario
  files and burns; the Inspector shows such a body's orbit read-only with a note.
- **Readouts** under the fields: periapsis and apoapsis *altitude* above the parent's surface,
  period, speed at periapsis/apoapsis, and a warning (not a block) when apoapsis lies outside the
  parent's sphere of influence ("will escape Earth's influence").
- **2D preview** (~300 × 220 px canvas, top-down view of the orbital plane, periapsis to the
  left like v1): the parent as a disc to scale (minimum a few px), the ellipse, periapsis and
  apoapsis markers joined by the line of apsides, and the body as a marker at its true anomaly.
  Interactions:
  - drag the **apoapsis marker** along the axis: changes apoapsis, keeps periapsis;
  - drag the **periapsis marker**: changes periapsis, keeps apoapsis (cannot go below the surface);
  - drag the **body marker** around the ellipse: changes the position on orbit;
  - click on empty canvas: sets eccentricity from the click's distance, as in v1;
  - mouse wheel over the canvas: zoom the preview.
- **Ghost orbit in 3D**: while a draft is open, the viewport draws the draft's orbit as a
  dashed line in a distinct colour around the parent, so the user sees it in context before
  pressing Add/Apply.

### A2. Add body ("add planets freely")

Add body (Ctrl+A, Bodies menu, scene-tree right-click on a parent "Add body here…") opens a
dialog:

- **Kind** first; choosing it fills defaults (owner can change all):

  | Kind | Mass | Radius | Default parent | Default orbit |
  |---|---|---|---|---|
  | Planet | 1 Earth mass | 1 Earth radius | the heaviest star | circular, a = 1.5 × outermost existing child's apoapsis (or 1 AU) |
  | Moon | 1 Moon mass | 1 Moon radius | selected planet, else first planet | circular, a = 1.5 × outermost child (or 30 parent radii) |
  | Satellite | 1000 kg | 5 m | selected body, else first planet | circular, 400 km altitude |
  | Asteroid | 1e15 kg | 5 km | the heaviest star | circular at 2.7 AU |
  | Star | 1 Sun mass | 1 Sun radius | none | — |
  | Black hole | 10 Sun masses | Schwarzschild | none | — |

- **Name** pre-filled and auto-suffixed if taken ("Satellite 2"), instead of an error.
- **Mass and radius** as number + unit dropdown (kg / Earth / Moon / Sun masses; m / km / Earth /
  Sun radii).
- **Parent** dropdown of massive bodies plus **"None (place freely)"**: shows position (km or AU)
  and velocity (km/s) relative to the current camera target instead of the orbit editor. This
  also makes the first body of an empty simulation possible.
- **Orbit** via the A1 editor (when there is a parent).
- **Appearance**: colour picker, texture (dropdown of `assets/textures/` plus "Browse…", with a
  thumbnail), day length.
- Add places the body and selects it; the camera does not jump unless the user picks Focus.

### A3. Bodies menu and scene tree

- **Bodies** menu in the menu bar: the body hierarchy as nested submenus (Sun ▸ Earth ▸ Moon);
  each body item has Focus, Edit…, Remove…; then a separator, Add body… (Ctrl+A).
- Scene tree: right-click on any row opens the same Focus / Edit / Add body here / Remove menu.
- **Remove asks for confirmation**, naming what happens to its children ("Moon and 3 satellites
  will orbit the Sun instead").
- Edit… selects the body and opens the A1 editor in the Inspector.

### A4. Focus

- A **"Focus: [Earth ▾]"** dropdown at the top-left of the viewport (searchable list, grouped by
  hierarchy), mirroring v1's Camera Controls target list.
- Keys: **F** focuses the selected body, **Home** returns to the default focus. Double-click and
  the Inspector's Focus button stay.

### A5. Time

- **Toolbar** above the viewport: Play/Pause button, a speed slider that snaps to the existing
  warp steps and labels them in human terms ("1 s = 1 h"), the simulation date/time, and the
  warp-limited indicator.
- **Simulation** menu: Play/Pause (Space, label toggles as in v1), Speed ▸ (radio list of
  steps), **Reset to start** (Ctrl+R: restore the scenario as last opened/created/saved,
  keeping camera and focus), Settings….
- **Settings** dialog: simulation name, max step (`max_dt`), max substeps, and "start paused".
- Optional scenario key `epoch` (ISO-8601 UTC, e.g. `"2000-01-01T12:00:00Z"`): when present, the
  toolbar shows a calendar date; otherwise elapsed time. `solar_system.toml` gets its J2000 epoch.

### A6. New simulation and unsaved changes

- **File ▸ New…** (Ctrl+N): name plus a starting point: Empty, a single Earth, Earth–Moon, Solar
  system (copies of the bundled scenarios). For "single Earth" the central body's name, mass,
  radius, day length and texture are editable, like v1's Configure dialog.
- A **dirty flag** set by any edit/add/remove/burn; New, Open and Quit ask Save / Don't save /
  Cancel when dirty.
- **Save on a bundled scenario** (anything under `scenarios/`) acts as Save As, so examples can't
  be overwritten by accident.

### A7. Lighting and rendering

A **View ▸ Lighting & display…** panel (dockable):

- **Light intensity** 30–500 % (v1's range).
- **Light colour**: presets 2000 K / 3000 K / 5500 K / 7000 K (v1's values) or a custom colour.
- **Ambient** level (how dark the night side is).
- **Light source**: Stars (default; every star lights the scene) / Camera headlight / Fixed
  direction. Replaces v1's "Planet as light source"; any body can be made to glow via the
  Inspector's "Emits light" toggle, which renders it emissive and lights others from it.
- Existing toggles move here too: orbits, trails, labels, exaggerate sizes, minimum size (px),
  trail length.
- These settings persist between runs (alongside the window layout), not in scenario files —
  except "Emits light", which is a body property saved in the scenario.

### A8. Inspector

- Readouts in friendly units (km/AU, km/s, degrees, days) — fixes the Phase 2 "raw metres" minor.
- Sections: Overview (kind, parent, mass, radius, distance and speed relative to parent), Orbit
  (A1 editor, collapsed until Edit), Appearance (colour, texture, day length, Emits light),
  Engine and Manoeuvres for spacecraft (B1–B6).
- Applying a new orbit clears that body's trail (Phase 2 minor M4).

## 7. Design — Part B: Spaceflight

### B1. Engines

- A satellite may have an **engine**: `isp` (s) and `propellant` (kg). Its `mass` is wet mass.
  Scenario: `engine = { isp = "320 s", propellant = "500 kg" }` on a body.
- **Delta-v remaining** = Isp · g0 · ln(m / (m − propellant)). Burns use the rocket equation to
  consume propellant. Spacecraft are test particles, so mass changes affect only the budget.
- New core module `core/propulsion.py` (pure, tested).

### B2. Burn directions

Every burn is given as **prograde / normal / radial** (m/s) relative to the craft's current
primary (from `find_primary`), at the moment of the burn: prograde along the relative velocity,
normal along r × v, radial completing a right-handed frame (pointing outward). Pure function in
core returning the 3×3 frame.

### B3. Instant burn

Inspector ▸ Engine: three Δv fields + **Burn now**. Insufficient propellant: the burn is scaled
down to what's available and an event is logged ("Burn cut short: out of propellant").

### B4. Manoeuvre nodes

- A spacecraft holds an ordered list of **nodes**: (time, prograde, normal, radial).
- **Add node** at: next periapsis, next apoapsis, ascending node, descending node, or "in …"
  (a duration). Nodes' Δv edited with typed fields plus drag (+/- buttons with fine/coarse steps).
- The Inspector shows per node: time until it ("T − 12 min"), Δv, and the resulting orbit's
  periapsis/apoapsis (osculating just after the burn, cheap).
- **Execution is exact:** the simulation lands a substep exactly on a node's time (core change:
  `Simulation.advance` never steps past the next scheduled event) and applies the burn as an
  impulse. Executed nodes disappear and are logged as events.
- Nodes are saved in scenarios as `[[body.maneuver]] time = "…", prograde = "…", normal = "…",
  radial = "…"`.

### B5. Predicted trajectory

- When the selected spacecraft has nodes (or a draft burn), draw its **predicted path**: copy the
  world, propagate N-body forward from now through every node to a horizon (default: 1.5 orbital
  periods after the last node, capped by step count), sampling the craft's position.
- **Draw it relative to the craft's primary**, not inertially: each sample is stored as an offset
  from the primary's predicted position at that time and drawn around the primary's current
  position. Otherwise a transfer orbit around Earth would smear along Earth's path around the Sun.
- Segments coloured by phase (before first node / after each node); markers for each node, the
  predicted periapsis/apoapsis, and where the path enters another body's sphere of influence
  ("Moon encounter in 3 d 4 h").
- **Budget:** recomputed when nodes change and then periodically; the work runs incrementally
  across frames (bounded slice per frame, < 4 ms) so the frame rate never drops; the line shows
  what's computed so far.

### B6. Delta-v budget

Inspector ▸ Engine shows: Δv remaining now, Δv planned (sum of nodes), Δv left after the plan; the
plan turns red if it exceeds what's available.

### B7. TLE import

- **File ▸ Import satellites (TLE)…** dialog with three sources: paste TLE text (2- or 3-line
  sets, many at once), open a `.tle`/`.txt` file, or **fetch from CelesTrak** by NORAD ID or by a
  small group (Space stations, GPS, Geostationary, Weather). Fetch shows a clear error offline.
- Conversion: SGP4 (`sgp4` package) propagates each TLE to the scenario's current date
  (`epoch` + world time; the dialog asks for/sets an epoch if the scenario has none — default:
  the TLE epoch of the first satellite), giving a TEME state treated as the parent planet's
  inertial frame (good to well under a degree, fine visually). Parent: Earth by name, else the
  user picks a planet.
- Imported satellites are ordinary bodies afterwards (no SGP4 after import, so they slowly drift
  from reality without drag/J2 — say so in the dialog). Imports are capped at 1,000 satellites
  per action with a warning.

## 8. Order of work

1. A1 orbit editor + ghost orbit (everything else uses it).
2. A2 Add body, A3 Bodies menu/tree, A4 Focus.
3. A5 time, A6 New/dirty/save-guard, A7 lighting, A8 Inspector.
4. B1–B3 engines and instant burns (core first).
5. B4 nodes with exact execution, B6 budget.
6. B5 predicted trajectory.
7. B7 TLE import.
8. Docs: README controls/menus, CONTRIBUTING, roadmap update (Phase 5 gains "3D drag handles for
   orbits and manoeuvre nodes").

## 9. Settled after the builder check (designer's calls — owner to confirm)

1. **Editing a body with children moves its whole family.** Apply (or a burn) on a body shifts
   every descendant by the same change in position and velocity, so moons and satellites keep
   their orbits around it. Neither adding nor editing gives the parent a reaction kick (as in
   Phase 2). Core gets a helper for "move body and descendants by Δr, Δv".
2. **Reset to start** restores an in-memory snapshot taken at Open, New and Save: everything —
   bodies, time, settings, propellant, manoeuvre nodes — and clears the dirty flag. Camera and
   focus stay (focus falls back to the default if that body no longer exists). The snapshot is
   scenario text, so `dumps_scenario` must round-trip every new key (`epoch`, `frame`, `engine`,
   `maneuver`, `emits_light`).
3. **Engines** are allowed on test-particle kinds (satellite, asteroid). Engine and nodes are
   fields on `Body`, so removing or absorbing a body removes them. Node times are simulation
   seconds (`world.time`); in scenario files they may be written as a duration from the scenario
   start ("2 h") or, when `epoch` is set, an ISO-8601 date; saving writes seconds. Nodes already
   in the past at load time are dropped and an event says so.
4. **Burn frames are evaluated at execution time**, against the craft's primary at that moment.
   The predictor executes burns the same way, so prediction and reality agree. Degenerate cases
   (relative speed ≈ 0, or r ∥ v) fall back to a defined frame (prograde = r̂ if v ≈ 0; normal from
   r × ẑ if r ∥ v) and log an event; the burn still happens.
5. **Scheduling lives in core.** `Simulation` builds its schedule from the bodies' node lists;
   `advance` ends a substep exactly at the next node time, applies the impulse, logs an event, and
   carries on (no pause; Simulation settings gets an optional "pause before each burn", default
   off). Warp accounting is unchanged. The predictor copies the world (`World.copy()`, new) and
   runs an ordinary `Simulation` on the copy, so burns fire through the same code path. Nodes are
   keyed by body id.
6. **Lighting:** the renderer keeps `MAX_LIGHTS = 4`; with more emitters, the 4 with the largest
   mass ÷ distance² from the camera target are used. Each light gets its own colour (the
   emitter's body colour), multiplied by the global light colour and intensity. Headlight and
   Fixed direction modes replace the star lights rather than adding to them.
7. **Persistence:** display/lighting settings go in `spacesim_settings.toml` next to the window
   layout file (`SpaceSim.ini`), git-ignored. View settings and camera moves never mark the
   scenario dirty; "Emits light" does.
8. **TLE time and frame:** if the scenario has no `epoch`, importing sets it so that *now*
   (current `world.time`) equals the first TLE's epoch, and the toolbar switches to calendar time;
   the dialog says this before importing. New optional scenario key `frame = "equatorial" |
   "ecliptic"` (default equatorial); imports into an ecliptic scenario rotate TEME by the J2000
   obliquity (23.439°). `solar_system.toml` gets `frame = "ecliptic"` and its J2000 epoch.
9. Smaller calls: the editor's minimum periapsis around a black hole is 3 × its Schwarzschild
   radius (the innermost stable circular orbit); typed fields use `parse_quantity`; dialogs are
   modal except the Lighting & display panel, which docks.

## 10. Left to the builder

Exact widget layout, colours, step sizes for +/- buttons, the preview's zoom behaviour, how the
incremental prediction slices its work, and file/module names inside the architecture rules.
