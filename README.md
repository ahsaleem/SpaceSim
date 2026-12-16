# SpaceSim

A space simulator written in Python. Planets, moons, satellites, stars and black holes all move under
real N-body gravity. Bodies are placed using ordinary orbital elements, and you can nest them as deep
as you like: a satellite of a moon of a planet of a star.

> **Status:** v0.3. The headless engine (Phase 1) is done. The 3D viewer (Phase 2) is next. Until it
> lands, the old PyQt version still lives in [`legacy/`](legacy/) (`cd legacy && python main.py`).

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -e ".[dev]"
pytest                          # everything should be green
python -m spacesim run scenarios/solar_system.toml --days 365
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
second (default 1e5).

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
  cli.py       headless runner
scenarios/     example scenarios
assets/        textures
docs/superpowers/  design spec and implementation plans (roadmap lives there)
legacy/        the original PyQt version, until the new viewer replaces it
```

The rule that keeps this easy to work on: **`core` never imports graphics or UI code.** All of the
physics can be tested in milliseconds without a window.
