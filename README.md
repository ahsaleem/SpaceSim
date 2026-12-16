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
| `Delete` | Remove the selected body |
| `Ctrl+S` / `Ctrl+O` | Save / open a scenario |

The keys work while the viewport or its window is focused. The Bodies panel (left) is a tree of who
orbits whom: click to select, double-click to focus. The Inspector (right) shows the selected body's
mass, radius and orbit. Edit the orbit fields and press Apply to change it.

## Menus

- **File:** Open... (`Ctrl+O`), Save (`Ctrl+S`), Save As..., Quit.
- **Edit:** Add body... adds a satellite, moon or other body in orbit around the selected body.
- **View:** toggle orbit lines, trails and exaggerated body sizes.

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

[[body]]
name = "Earth"
kind = "planet"            # star | planet | moon | satellite | asteroid | black_hole
mass = "1 Mearth"          # numbers are SI; strings may carry units
radius = "6371 km"
texture = "earth_day.jpg"  # looked up in assets/textures/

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

- **Phase 3:** spaceflight (burns and manoeuvres) and TLE/NORAD import (the `[tle]` extra is already
  declared for it).
- **Phase 4:** asteroid belts, planetary rings and black-hole lensing.
- **Phase 5:** polish.

The full design is in [docs/superpowers/specs/2026-12-16-spacesim-v2-design.md](docs/superpowers/specs/2026-12-16-spacesim-v2-design.md).
