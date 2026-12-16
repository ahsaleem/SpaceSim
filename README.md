# SpaceSim

A space simulator written in Python. Planets, moons, satellites, stars and black holes all move under
real N-body gravity. Bodies are placed using ordinary orbital elements, and you can nest them as deep
as you like: a satellite of a moon of a planet of a star.

![SpaceSim showing Earth, the Moon's orbit and the Inspector](docs/screenshot.png)

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -e ".[dev]"
spacesim                        # opens scenarios/earth_moon.toml
```

Pass a scenario to open it instead: `spacesim scenarios/solar_system.toml`. The viewer needs
OpenGL 3.3. Add `--frames 300` to have it exit by itself after 300 frames.

## Controls

| Input | Action |
|---|---|
| Left-drag in the viewport | Orbit the camera around its target |
| Mouse wheel | Zoom |
| Click a body | Select it (click empty space to deselect) |
| Double-click a body | Select it and focus the camera on it |
| `Space` | Pause / resume |
| `.` and `,` | Faster / slower time warp |
| `F` | Focus the selected body |
| `Home` | Return to the default focus |
| `Delete` | Remove the selected body (asks first) |
| `Ctrl+N` / `Ctrl+O` / `Ctrl+S` | New / open / save a scenario |
| `Ctrl+A` | Add a body |
| `Ctrl+R` | Reset to start |

The keys work while the viewport or its window is focused. A time toolbar (play/pause, speed, date) runs
along the top of the Viewport window, and a Focus drop-down in its corner picks what the camera follows.
The Bodies panel (left) is a tree of who orbits whom: click to select, double-click to focus,
right-click for Focus / Edit / Add body here / Remove. The Inspector (right) shows the selected body's
mass, radius and orbit in friendly units.

### Editing an orbit

Press **Edit orbit** in the Inspector (or Edit... in a body's menu). Each element has a typed field and
+/- buttons, and below them is a 2D preview of the orbit. Drag the periapsis or apoapsis marker, or
drag the body around the ellipse; click empty canvas to set the eccentricity; use the mouse wheel to
zoom the preview. While you edit, the new orbit shows as a dashed ghost in the 3D view. **Apply**
ends the edit and moves the body (and its moons) to the new orbit; Cancel discards it.

Every typed field accepts units (`400 km`, `0.3 AU`, `28.5 deg`), and a value that cannot be read
gives a readable error instead of being ignored.

## Menus

- **File:** New... (`Ctrl+N`), Open... (`Ctrl+O`), Save (`Ctrl+S`), Save As..., Quit. New, Open and Quit
  ask first if there are unsaved changes. Saving a bundled scenario acts as Save As.
- **Bodies:** the body hierarchy as submenus (Focus, Edit..., Remove... for each body), then Add body...
  (`Ctrl+A`). Remove asks for confirmation and says what happens to the body's children.
- **Simulation:** Play/Pause, Speed, Reset to start (`Ctrl+R`), Settings... (name, max step, max
  substeps, start paused).
- **View:** toggle orbit lines, trails and exaggerated body sizes; Lighting & display...

### Add body

Add body... opens a dialog. Pick a **kind** first and it fills in sensible defaults:

| Kind | Mass | Radius | Default parent |
|---|---|---|---|
| Planet | 1 Earth mass | 1 Earth radius | the heaviest star |
| Moon | 1 Moon mass | 1 Moon radius | the selected planet, else the first planet |
| Satellite | 1000 kg | 5 m | the selected body, else the first planet |
| Asteroid | 1e15 kg | 5 km | the heaviest star |
| Star | 1 Sun mass | 1 Sun radius | none |
| Black hole | 10 Sun masses | 0 (no surface) | none |

The name is made unique for you ("Satellite 2"). Choose a parent and set its orbit with the orbit
editor, or choose "None (place freely)" and type a position and velocity relative to the camera target.
The new body is selected but the camera does not jump.

### Lighting & display

View > Lighting & display... is a dockable window: light intensity (30-500 %), light colour (2000 K,
3000 K, 5500 K, 7000 K or a custom colour), ambient level, and the light source (stars, a camera
headlight, or a fixed direction). Any body can glow and light the others: tick **Emits light** in its
Inspector. These settings persist between runs in `spacesim_settings.toml` in the working directory.

## Headless CLI

The engine also runs without a window, which is handy for checking a scenario:

```bash
spacesim-cli run scenarios/solar_system.toml --days 365
```

```
body             primary           distance km        e     period d
Sun              -                           -        -            -
Mercury          Sun                66,919,574   0.2056       87.968
...
Moon             Earth                 355,247   0.0845       27.542
collisions: 0
energy drift: 1.05e-12
```

Options: `--days` sets how much time to simulate (default 1). `--warp` sets simulated seconds per real
second (default 1e5). `python -m spacesim run ...` does the same thing.

## Scenarios

Scenarios are TOML files in [`scenarios/`](scenarios/):

| File | What's in it |
|---|---|
| `earth_moon.toml` | Earth, Moon, ISS, GPS and GEO satellites, plus a probe orbiting the Moon |
| `solar_system.toml` | The Sun, 8 planets and the Moon, from JPL J2000 elements |
| `black_hole_flyby.toml` | A 5 solar-mass black hole ploughs through a three-planet system |

### Writing your own

```toml
name = "My system"
max_dt = "10 s"            # largest integration step; smaller is more accurate
epoch = "2000-01-01T12:00:00Z"   # optional: show calendar dates instead of elapsed time
frame = "equatorial"       # optional: "equatorial" (default) or "ecliptic"
start_paused = false       # optional: open with time paused

[[body]]
name = "Earth"
kind = "planet"            # star | planet | moon | satellite | asteroid | black_hole
mass = "1 Mearth"          # numbers are SI; strings may carry units
radius = "6371 km"
texture = "earth_day.jpg"  # looked up in assets/textures/
# emits_light = true       # optional: this body glows and lights the others (stars always do)

[[body]]
name = "Moon"
kind = "moon"
parent = "Earth"           # orbit below is relative to this body
mass = "7.342e22 kg"
radius = "1737.4 km"
orbit = { a = "384400 km", e = 0.0549, i = 5.145 }   # angles in degrees

[[body]]
name = "Probe"
kind = "satellite"
parent = "Moon"            # satellites can orbit moons (or anything else)
mass = 500
radius = "2 m"
orbit = { a = "2000 km", i = 90, nu = 45 }
```

- **Units:** `m`, `km`, `AU`, `kg`, `Msun`, `Mearth`, `s`, `min`, `h`, `d`, `yr`, `deg` and `rad`.
- **Orbit keys:** `a`, `e`, `i`, `raan`, `argp`, and either `nu` (true anomaly) or `M` (mean anomaly).
- **Placing a body by position instead:** use `state = { pos = [x, y, z], vel = [vx, vy, vz] }` (m and
  m/s, relative to the parent) in place of `orbit`.
- **Who pulls on whom:** stars, planets, moons and black holes pull on everything. Satellites and
  asteroids are pulled but are too light to pull back.
- **Collisions:** bodies that touch merge. A satellite that hits a planet is destroyed.

## Project layout

```
src/spacesim/
  core/        pure NumPy engine: no graphics, no UI, fully unit-tested
    units.py        constants + parse_quantity("384400 km")
    bodies.py       Body, BodyKind
    world.py        body metadata + position/velocity arrays, stable ids
    gravity.py      vectorised N-body accelerations
    integrators.py  leapfrog (symplectic) integrator
    kepler.py       orbital elements <-> state vectors
    hierarchy.py    sphere of influence: who orbits whom
    collisions.py   merges and impacts
    simulation.py   time warp and substepping
    scenario.py     TOML load/save
  render/      ModernGL drawing: camera, shaders, textures, trails (no UI toolkit)
  app/         imgui-bundle desktop viewer: state, commands, panels, viewport, entry point
  cli.py       headless runner
scenarios/     example scenarios
assets/        textures
tests/         pytest suite (GL tests are marked `gl`)
docs/superpowers/  design spec and implementation plans
```

The rule that keeps this easy to work on: **`core` never imports graphics or UI code.** All of the
physics can be tested in milliseconds without a window. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Roadmap

- **Phase 3:** 3A friendly controls (done) and 3B spaceflight: burns, manoeuvres and TLE/NORAD import
  (the `[tle]` extra is already declared for it).
- **Phase 4:** asteroid belts, planetary rings and black-hole lensing.
- **Phase 5:** polish, including dragging orbits and manoeuvre nodes directly in the 3D view.

The full design is in [docs/superpowers/specs/2026-12-16-spacesim-v2-design.md](docs/superpowers/specs/2026-12-16-spacesim-v2-design.md).
