# SpaceSim

A space simulator written in Python. Planets, moons, satellites, stars and black holes all move under
real N-body gravity. Bodies are placed using ordinary orbital elements, and you can nest them as deep
as you like: a satellite of a moon of a planet of a star.

![SpaceSim showing Earth, the Moon's orbit and the Inspector](docs/screenshot.png)

![A transfer stage with a planned LEO-to-GEO Hohmann transfer, its predicted path and its Delta-v budget](docs/spaceflight.png)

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
| `Delete` | Remove the selected body or belt (asks first) |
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
  substeps, start paused, pause before each burn, Drag and J2).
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

## Celestial zoo

![Saturn with its rings, casting a shadow on the ring plane, and its moons](docs/zoo.png)

- **Belts.** A belt is thousands of rocks drawn as particles on Kepler orbits about a parent body (or
  about a pair of bodies). Rocks are not simulated as bodies, so they cost almost nothing to move;
  they are not pulled by or pulling on anything. A distant belt fades into a translucent band (level
  of detail); up close its rocks are drawn as points 1-3 pixels across. A scenario may hold at most
  50,000 rocks in total, and 20,000 per belt. Add one with Bodies > Add belt... or edit it in the
  Inspector; Remove belt... and the Delete key ask before removing it.
- **Rings.** Give a planet `rings = { inner = "74500 km", outer = "136780 km" }`. The rings lie in the
  planet's equatorial plane (its `pole`), are banded, and the planet casts a shadow on them.
- **Comets.** Mark an asteroid with `comet = true`. Near a star it grows an ion tail pointing away from
  the star and a curved dust tail.
- **Binary stars.** Two comparable bodies of the same kind that orbit each other closely are treated
  as a binary. A body or belt far outside the pair (more than three times their separation) orbits the
  pair's barycentre, and its orbit is shown and edited that way. Give the lighter star the heavier one
  as its `parent`, and make the masses unequal, so the pair can be recognised.

```toml
[[body]]
name = "Saturn"
kind = "planet"
mass = "5.683e26 kg"
radius = "58232 km"
pole = [0.0855, 0.0732, 0.9936]
rings = { inner = "74500 km", outer = "136780 km", color = [0.85, 0.8, 0.7], opacity = 0.8 }

[[body]]
name = "Halley's Comet"
kind = "asteroid"
parent = "Sun"
mass = "2.2e14 kg"
radius = "5.5 km"
comet = true
orbit = { a = "17.83 AU", e = 0.967, i = 162.3 }

[[belt]]
name = "Main belt"
parent = "Sun"                # or a list of two bodies: ["Star A", "Star B"]
inner = "2.1 AU"
outer = "3.3 AU"
count = 12000                 # required
max_e = 0.15                  # optional: largest eccentricity (default 0.1)
tilt = 0                      # optional: mean-plane tilt in degrees
spread = 6                    # optional: scatter above and below the plane, degrees
color = [0.6, 0.55, 0.5]      # optional
seed = 0                      # optional: same seed, same belt
```

View > Lighting & display has **Belts**, **Rings** and **Comet tails** checkboxes to hide each of
them, which helps on slower graphics cards.

## Spaceflight

Satellites and asteroids can carry an engine, burn it, and plan manoeuvres. Open
`scenarios/leo_to_geo.toml` (`spacesim scenarios/leo_to_geo.toml`), select **Transfer Stage** and press Play:
it flies a two-burn Hohmann transfer from a 7,000 km orbit to geostationary orbit.

- **Engines.** Select a satellite or asteroid and open **Engine** in the Inspector. **Add engine** gives it
  an Isp of 300 s and propellant of a quarter of its mass; edit **Isp (s)** and **Propellant (kg)** as typed
  fields (units are accepted). **Remove engine** takes it away. Planets, moons and stars cannot have engines.
- **Delta-v budget.** The rocket equation gives *Delta-v remaining* from Isp, propellant and mass.
  *Delta-v planned* is the sum of all nodes, and *Delta-v after plan* is what is left. Planned turns red
  when it exceeds what remains. A burn that asks for more than the tanks hold is cut short when they run dry, and the Events panel says so.
- **Burn now.** Type **Prograde**, **Normal** and **Radial** in m/s and press **Burn now**: an instant
  impulse. Prograde is along the velocity relative to the body it orbits, Normal is the orbit's axis
  (r x v), and Radial points outward on a circular orbit.
- **Manoeuvre nodes.** Pick a placement beside **Add node** and press it: *Next periapsis*, *Next apoapsis*,
  *Ascending node*, *Descending node*, or *In...* a time from now (seconds, or with a unit such as
  `10 min`). Each node shows a countdown, its |dv| and the Pe / Ap altitudes of the orbit after it. Edit its
  Prograde / Normal / Radial values by typing or with the -10, -1, +1 and +10 m/s buttons, or press
  **Remove node**. A node fires exactly at its time, in the burn frame of that moment.
- **Predicted path.** While a craft with an engine and a plan (nodes, or a non-zero Burn now draft) is
  selected, its future path is drawn in the viewport, with labels for each node ("Node 1  T-00:10:00"),
  periapsis and apoapsis ("Pe ..." / "Ap ..."), and any encounter or impact with another body. Pe and Ap
  labels are hidden on near-circular orbits. The path is computed a few milliseconds per frame, so a long
  plan appears gradually and the window stays responsive.
- **Pause before each burn.** Simulation > Settings... has a **Pause before each burn** checkbox: the
  simulation stops just before each node fires, so you can look before you press Play.
- **Events.** Burns, merges and impacts are logged in the Events panel ("No events yet." until something
  happens).

### Importing satellites from TLEs

File > **Import satellites (TLE)...** opens a dialog with three sources:

- **Paste** two-line (or three-line, with names) element sets.
- **File**: choose a `.tle` or `.txt` file (up to 5 MB).
- **CelesTrak**: fetch one satellite by **NORAD ID** (for example 25544 for the ISS), or tick *Use a group
  instead of a NORAD ID* and pick Space stations, GPS, Geostationary or Weather. This is the only feature
  that uses the network.

The dialog lists how many satellites are ready and what is wrong with the rest. Choose the **Parent** planet
and press **Import**. At most 1,000 satellites are imported at a time ("Only the first 1,000 will be
imported"). Imported satellites feel Earth's J2 and a simple atmosphere
(see Drag and J2 below), so they stay near their real tracks for days but slowly drift. If the scenario has no date yet, importing sets one, so that now is the first
satellite's TLE epoch.

### Drag and J2

Two small perturbations make orbits behave like real ones:

- **J2 oblateness.** A planet that is not perfectly round (Earth bulges at the equator) tugs on
  satellites unevenly, so their orbital planes slowly turn (nodal regression) and their perigees rotate.
- **Atmospheric drag.** A body with *atmosphere* slows satellites and asteroids that pass through its
  air, using a standard density table up to 2,000 km of altitude. Low orbits decay; high ones are
  untouched.

Simulation > Settings... has a **Drag and J2** checkbox (on by default) that switches both off for
plain gravity. The Inspector's **Physics** section edits them per body: planets, moons and stars get a
**J2** value and an **Atmosphere** checkbox, and satellites and asteroids get **Drag (Cd*A/m)** in
m^2/kg (0 = no drag, at most 100).

In scenario files, bodies take `j2` (dimensionless, below 0.1), `pole` (spin axis, default +z),
`atmosphere` (true/false) and `drag` (m^2/kg); the top level takes `perturbations = false` to turn the
whole thing off. The bundled scenarios give Earth `j2 = 1.08263e-3` and `atmosphere = true`.

Imported TLE satellites get their drag from the element set's B* term (Cd*A/m = 2 B* / 0.15696615,
capped at 100 m^2/kg), or a default of 0.01 m^2/kg when B* is zero or negative. Measured against SGP4,
the ISS after 3 days is 28 km off with drag and J2, versus 2,410 km with plain gravity, and the
modelled nodal regression is within 0.5 % of theory.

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
| `leo_to_geo.toml` | A transfer stage with an engine and two planned burns from low Earth orbit to GEO |
| `black_hole_flyby.toml` | A 5 solar-mass black hole ploughs through a three-planet system |
| `saturn.toml` | Saturn with its rings and six major moons in the ring plane |
| `binary_star.toml` | Two stars, a circumbinary planet and a belt around the pair (opens paused) |

`solar_system.toml` also includes a 12,000-rock main asteroid belt and Halley's Comet. Halley is
moved for show: it starts near perihelion, about 0.9 AU from the Sun with its tail out, rather than
at its real J2000 position near aphelion.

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
- **Engines and manoeuvres:** a satellite or asteroid may carry an engine and burn nodes (see below).
- **Collisions:** bodies that touch merge. A satellite that hits a planet is destroyed.

### Engines, manoeuvre nodes and pausing

```toml
pause_before_burn = true     # optional, top level: stop just before each node fires

[[body]]
name = "Stage"
kind = "satellite"
parent = "Earth"
mass = "1000 kg"
radius = "3 m"
orbit = { a = "7000 km" }
engine = { isp = "320 s", propellant = "800 kg" }   # satellites and asteroids only

[[body.maneuver]]
time = "10 min"              # when the node fires
prograde = 2336.8            # m/s; normal and radial are optional too
```

- **`engine`:** `isp` (default unit `s`) and `propellant` (default unit `kg`), both required.
- **`[[body.maneuver]]`:** `time` is required. It is seconds from the scenario's start, a quantity such as
  `"10 min"`, or an ISO-8601 date with a time zone (`"2026-01-01T12:00:00Z"`, which needs `epoch` to be
  set). `prograde`, `normal` and `radial` default to 0 and take `m/s`. A node needs an engine, and nodes
  already in the past when the scenario opens are dropped with a note in Events.
- **`pause_before_burn`:** a top-level boolean, false by default.
- Reset to start restores the propellant and the nodes.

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
    propulsion.py   engines, rocket equation
    maneuvers.py    burns and manoeuvre nodes
    prediction.py   predicted paths and their markers
    tle.py          TLE parsing and SGP4 states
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

- **Phase 3:** done. 3A friendly controls and 3B spaceflight: burns, manoeuvres, predicted paths and
  TLE/NORAD import.
- **Phase 4:** 4A (drag and J2 for imported satellites) and 4B (asteroid belts, planetary rings,
  comets with tails and binary stars) are done. Black-hole lensing is still to come.
- **Phase 5:** polish, including dragging orbits and manoeuvre nodes directly in the 3D view.

The full design is in [docs/superpowers/specs/2026-12-16-spacesim-v2-design.md](docs/superpowers/specs/2026-12-16-spacesim-v2-design.md).
