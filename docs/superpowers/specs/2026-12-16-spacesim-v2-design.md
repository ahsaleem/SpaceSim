# SpaceSim v2: Design

**Date:** 2026-12-16
**Status:** Proposed

## 1. Where the project is today

About 5,300 lines of Python across 23 modules: PyQt5 for the windows, the deprecated `QGLWidget` with fixed-function OpenGL (`glBegin`/`gluSphere`) for drawing, and a hand-written Kepler propagator.

What already works: one textured planet, Keplerian satellites, a trackball camera, a TLE importer (skyfield) and a satellite configuration dialog.

What limits it, and why patching won't fix it:

| Problem | Where | Effect |
|---|---|---|
| Every satellite follows a fixed Kepler orbit around one planet. There's no gravity between bodies. | `Orbit.py`, `Simulation.py` | You can't build moons, multi-planet systems, asteroids or black holes on top of this. Each one would need its own special case. |
| A "satellite of a satellite" freezes its offset from its parent (`relative_orientation`) and only changes the radius | `Orbit._update_relative_position` | Child orbits are wrong. This is the TODO in `main.py`. |
| Simulation speed is set by the Qt timer interval (`1000*dt/speed` ms) | `SimulationDisplay.__init__` | Above about 1000×, the timer can't fire fast often enough, so time warp stops working. |
| The scene is scaled to the largest apoapsis (`scale = 25/ra_max`) | `SimulationDisplay.paintGL` | Adding one distant satellite shrinks the planet to a dot. This is the main rendering bug. |
| Points are stored in spherical coordinates (`PointPol`), and adding two points converts to Cartesian and back | `PointPol`, `PointCart` | Slow, gives up near the poles (`get_phi` is abstract in `PointCart`), and hard to reason about. |
| Each orbit line makes 63 Python calls to a bisection Kepler solver, every frame | `draw_ellipse` | Frame rate drops as satellites are added. |
| No tests, no git, dead code (`src/assets/__init__.py` is an old copy of `MainWindow` with broken imports) | n/a | Any change risks breaking something without anyone noticing. |

## 2. Tech stack decision

**Stay in Python. Replace almost everything else.**

| Layer | Today | v2 | Why |
|---|---|---|---|
| Language | Python 3 | **Python ≥ 3.11** | It's your language and it's fast enough once the maths is vectorised. 3.11 adds `tomllib`. |
| Maths and physics | `math` + polar points | **NumPy** (float64, structure-of-arrays) | One vectorised N-body step costs microseconds. The physics is pure functions and easy to test. |
| Window and UI | PyQt5 dialogs | **Dear ImGui via `imgui-bundle`** | One pip wheel provides the window, OpenGL context, docking and plots. Each panel is a few lines of immediate-mode code with no signals or slots. Debug and inspector panels are nearly free to add. |
| 3D rendering | Fixed-function GL, `QGLWidget` | **ModernGL** (OpenGL 3.3 core, GLSL shaders) | A small Pythonic wrapper over modern GL. Instancing, framebuffers and shaders make thousands of asteroids, glow and black-hole lensing possible. |
| Scenario files | Custom text dump | **TOML** (`tomllib` + `tomli-w`) | Easy to write by hand (`a = "384400 km"`) and easy to read in diffs. |
| Images | Qt `QImage` | **Pillow** | Loads textures. |
| TLE import | skyfield (required) | skyfield as an **optional extra** `[tle]` | Keeps the core install small. |
| Tooling | none | **pytest**, **ruff**, `pyproject.toml`, git | `pip install -e ".[dev]" && pytest` is all a new contributor needs to start. |

Runtime dependencies: `numpy`, `moderngl`, `imgui-bundle`, `pillow`, `tomli-w`. All have wheels for Python 3.12 on Windows, macOS and Linux (checked 2026-12-16).

**Alternatives I considered and rejected:**
- **TypeScript + three.js:** the best rendering and it runs in a browser, but it means leaving Python.
- **Rust + Bevy:** the fastest option, but much harder for newcomers to pick up.
- **pygfx / wgpu:** a nice modern option, but its API still changes before 1.0.
- **Panda3D / Ursina:** both come with their own scene graph and app model, and the precision problems at solar-system scale are harder to control.
- **Keeping Qt + PyOpenGL and patching it:** the problems in §1 are architectural, so patches wouldn't fix them.

## 3. Architecture

```
src/spacesim/
  core/        # pure NumPy, no GL, no UI, 100% unit-tested
    units.py        constants + parse_quantity("384400 km")
    bodies.py       Body, BodyKind
    world.py        World: body metadata + pos/vel arrays (SoA), stable ids
    gravity.py      vectorised accelerations (massive x all)
    integrators.py  leapfrog (kick-drift-kick, symplectic)
    kepler.py       elements <-> state vectors, Kepler solver, conic sampling
    hierarchy.py    sphere of influence, find_primary
    collisions.py   merge / absorb / impact events
    simulation.py   time warp, substepping, pause, energy diagnostic
    scenario.py     TOML load/save
  render/      # ModernGL, depends on core only
  app/         # imgui-bundle shell, depends on core + render
  cli.py       # headless runner
scenarios/     # *.toml: earth_moon.toml, solar_system.toml, black_hole_flyby.toml
assets/textures/
tests/
legacy/        # old code, kept for reference until v2 matches it, then deleted
```

Key decisions:

1. **Real N-body gravity, with cheap test particles.** Stars, planets, moons and black holes are *massive*: they pull on everything. Satellites and asteroids are *test particles*: they're pulled but don't pull back. The cost is O(N_massive × N_total), so 10,000 asteroids around 10 planets is cheap.
2. **Orbital elements are for input and display only.** You create a body from Keplerian elements relative to any parent, including a satellite of a moon of a planet. The integrator then evolves real state vectors. Orbit lines show the *osculating* conic around the body's current *primary*, found by sphere of influence. This fixes satellites of satellites properly, and it handles escapes and captures for free.
3. **SI units internally (m, kg, s, rad), float64.** Unit strings are accepted only in scenario files and the UI.
4. **Bodies have stable integer ids.** Array indices change when a body is removed; ids never do. The UI holds ids.
5. **Simulation time is separate from frame rate.** `Simulation.advance(real_seconds)` runs ceil(warp × real / max_dt) fixed substeps, capped at `max_substeps`. If the cap is hit, the simulation runs *behind* the requested warp rather than taking larger, less accurate steps, and sets `warp_limited` so the UI can say so.
6. **Rendering at solar-system scale:** a floating origin (positions are made relative to the camera target in float64, then cast to float32), a logarithmic depth buffer, and a minimum on-screen size so a 50 m satellite next to a planet is still visible and clickable. No more "scale to the largest orbit".

## 4. Roadmap

Each phase gets its own plan file in `docs/superpowers/plans/`.

| Phase | Deliverable | Plan |
|---|---|---|
| **1. Core engine** | Headless N-body engine, Kepler maths, scenarios, CLI. Fully tested. | `2026-12-16-phase1-core-engine.md` |
| **2. Viewer** | imgui-bundle + ModernGL app: textured planets, orbits, trails, picking, inspector, time controls, add/remove bodies, save/load. Feature parity with v1, then delete `legacy/`. | `2026-12-16-phase2-viewer.md` |
| **3. Friendly controls + Spaceflight** (done) | **3A Friendly controls** (orbit editor with 2D preview, Add body kinds, Bodies menu, focus, time toolbar, lighting; plan `2026-12-16-phase3a-friendly-controls.md`) / **3B Spaceflight**:  Propulsion: impulsive burns, maneuver nodes with predicted-trajectory preview, delta-v budget. TLE import (the `sgp4` package) into an Earth scenario. | `2026-12-16-phase3b-spaceflight.md` |
| 4. Celestial zoo | **4A Drag and J2** (done): atmospheric drag and J2 oblateness, so imported TLE satellites track their real positions beyond a few days. **4B Celestial zoo** (done): asteroid belts (procedural, instanced, thousands of particles), planetary rings, comets with tails, binary stars. Still to come: black holes with a gravitational-lensing post-process shader and accretion disk. | later |
| 5. Polish | Drag orbits and manoeuvre nodes directly in the 3D view. Atmosphere scattering shader, bloom, skybox, screenshots and video capture, in-app scenario editor, optional numba / Barnes–Hut once N_massive > 2,000. | later |
