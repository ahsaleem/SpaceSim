# Contributing

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

## Tests and lint

```bash
pytest -m "not gl"    # fast, no GPU or OpenGL needed
pytest                # everything; GL tests skip themselves if no context can be created
ruff check .
```

Tests that need an OpenGL context are marked `@pytest.mark.gl`. Please run both pytest and
`ruff check .` before sending a change.

## Architecture rule

```
core  <-  render  <-  app
```

- `spacesim.core` is pure NumPy. It never imports `render` or `app`.
- `spacesim.render` may import `core`, but never `imgui_bundle`. It only knows about ModernGL.
- `spacesim.app` may import both. Keep logic that doesn't need imgui in `app/commands.py` so it can be
  unit-tested without a window.
- After any hand edit of `world.pos`, `world.vel` or a `Body` field, call `world.invalidate()` so cached
  derived data (hierarchy, orbits) is rebuilt.

## Adding a body kind

1. Add a member to `BodyKind` in `src/spacesim/core/bodies.py`. Its value is the `kind` name used in
   scenario TOML files.
2. If the body is massless (pulled by gravity but too light to pull back), add it to
   `TEST_PARTICLE_KINDS` in the same file.
3. Add a branch for it in `src/spacesim/render/renderer.py` (the places that already switch on
   `BodyKind.STAR` and `BodyKind.BLACK_HOLE`). Shaders live in `src/spacesim/render/shaders/`.
4. Add the kind to the list in the README's scenario section, and add a test (a scenario round trip in
   `tests/core/test_scenario.py` is a good model).

## Adding a scenario

Put a TOML file in `scenarios/`: `tests/core/test_scenario.py` runs every bundled scenario. If the
scenario has behaviour to check (like `leo_to_geo.toml`, whose two burns must end in GEO), add a test
that loads it and runs it with `Simulation.run_until`. Engines and `[[body.maneuver]]` nodes are
allowed only on satellites and asteroids. Keep GUI runs to `spacesim --frames 300` or fewer, without input.
