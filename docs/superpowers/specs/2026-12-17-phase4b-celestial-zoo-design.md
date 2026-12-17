# Phase 4B: Celestial zoo (design)

Status: draft for the owner's approval. This is part two of Phase 4. 4A (drag and J2) is merged. 4C (black-hole lensing) comes later.

## Intent

The owner wants SpaceSim to be fun to look at ("the eye candy mostly works"). 4B adds the things people expect to see in a space sim, none of which SpaceSim draws today:
- asteroid belts with thousands of rocks
- planetary rings
- comets with tails
- binary stars

Success means opening a bundled scenario, seeing something striking, and being able to add the same things to your own scenarios from the UI.

## Goals

1. **Asteroid belts.** A belt is one object holding up to 20,000 rocks. A scenario may hold up to 50,000 rocks across all its belts.
   - The rocks orbit a parent body on Keplerian orbits, so they travel along with a moving parent.
   - They are drawn as small lit points, sized by distance.
   - Belts are created from **Add > Belt...**, with these fields:
     - parent
     - inner and outer radius
     - count
     - maximum eccentricity
     - tilt (inclination of the belt plane)
     - spread (inclination scatter)
     - colour
   - In the Bodies menu a belt appears as one entry under its parent. The Inspector edits its parameters, and the belt can be removed.
   - Rocks cannot be picked one by one.
   - Saving stores the belt's parameters and a random seed, not 20,000 positions. Reloading reproduces the same rocks.
2. **Planetary rings** are a field on a body: `rings = { inner, outer, color, opacity }`.
   - They are drawn as a flat, semi-transparent annulus in the body's equatorial plane, which is set by its `pole` (from 4A).
   - The annulus has procedural radial banding.
   - It is lit by the star, and the planet's shadow falls across it, tested analytically against a sphere in the fragment shader.
   - The Inspector has a Rings section for planets.
3. **Comets** are a flag on an asteroid: `comet = true`.
   - The comet draws a glowing coma and two additive tails:
     - **Ion tail:** straight, bluish, pointing directly away from the brightest star.
     - **Dust tail:** yellowish, curved toward the comet's trailing direction.
   - Tail length and brightness grow as roughly 1/r² toward the star, and the tail fades out beyond about 5 AU.
   - Comet physics stays a plain test particle.
   - The Inspector has a "Comet" checkbox for asteroids.
4. **Binary stars.** The physics already works, and up to 4 lights are already supported. The work is:
   - a bundled `binary_star.toml`: two Sun-like stars, a circumbinary planet, and a circumbinary belt;
   - making sure orbit lines, the hierarchy and the "primary" of a circumbinary planet behave sensibly. See the risks below.
5. **Bundled scenarios.**
   - `saturn.toml`: Saturn with rings, Titan and a few inner moons.
   - `binary_star.toml`, as above.
   - `solar_system.toml` gains a main asteroid belt (2.1–3.3 AU around the Sun) and Halley's Comet.
6. **Docs.** A README section and a screenshot, `docs/zoo.png`.

7. **The owner's priority.** The owner reviewed this on 2026-12-17: looking cool without being too intensive matters more than intricate detail or accuracy. Belt rocks are simple rocks.
   - No J2, no drag, no collisions.
   - Belts "merge into a small object" from afar. I read this as a level-of-detail rule:
     - When a belt is small on screen, its rocks fade into one translucent band drawn like a ring, with a radial density profile, and the per-rock maths is skipped entirely.
     - Rocks are fully drawn when the belt's outer diameter covers more than 600 px on screen.
     - Only the band is drawn below 200 px.
     - In between, the two crossfade.

## Non-goals

- Belt rocks are not N-body particles. They don't feel planets (so there are no Kirkwood gaps), don't collide, and aren't affected by drag or J2.
- Rings are not physical: no ring particles and no ring gravity.
- Comet tails have no physics: no outgassing thrust and no mass loss.
- 4C's gravitational lensing and accretion disk. The current black-hole ring stays as it is.

## Anti-goals

- **A frame-rate drop that makes the zoo unpleasant.** Targets:
  - belt update and draw take ≤ 3 ms per frame for 20,000 rocks;
  - the cost is independent of time warp;
  - rings and tails are a handful of draw calls.
- **Belts cluttering the UI.** No 20,000-row lists anywhere.
- **Breaking existing scenarios or saves.** Files without the new keys load and run as before.

## Approaches

### Belts (the main decision)

| | Approach | Trade-off |
|---|---|---|
| **A (chosen)** | Kinematic Kepler on the CPU. Each rock has fixed orbital elements. Each frame, NumPy solves Kepler's equation for every rock (float64, vectorised) relative to the parent's current position. | About 1–2 ms for 20,000 rocks, independent of time warp, exact, and testable in core. The rocks don't feel other planets. |
| B | N-body test particles. Rocks join the integrator like satellites. | Real resonances, but the cost multiplies by substeps: up to 500 per frame at high warp, so 20,000 × 500 is impossible in real time. It would also flood every per-body code path. |
| C | Kepler solved on the GPU in the vertex shader. | Nearly free, but float32 loses precision on large times, and it can only be tested with a GPU. |

### Rings

A single textured annulus mesh per ringed body, with a shadow test in the shader. This is chosen over a particle ring, which would be costly and look noisy at a distance.

### Comet tails

Camera-facing ribbons (two triangle strips per comet) built on the CPU each frame from the star direction and the comet's velocity, then drawn additively. This is chosen over a particle system, which would cost far more for a similar look.

## The how

These are the owner's outcome goals with my calls on how to build them:
- **Core.**
  - `core/belts.py` holds the frozen `Belt` dataclass:
    - `id`, `parent_id`, `inner`, `outer`, `count`, `max_e`, `tilt`, `spread`, `color`, `seed`, `name`
    - generated element arrays, cached and rebuilt from the seed
  - `belt_positions(belt, parent_pos, mu, t) -> (count, 3)` computes the positions.
  - The Simulation (or World) holds a list of belts. Removing a belt's parent removes the belt and posts a Notice.
  - Rings and the comet flag are Body fields: `rings: Rings | None` and `comet: bool`.
  - All of these round-trip through scenario TOML as `[[belt]]` tables, `rings = {...}` and `comet = true`.
- **Render.** The renderer gets three new draw passes:
  - **Belt points:** a dynamic VBO and GL_POINTS with a distance-attenuated size, lit by the main star's direction.
  - **Ring annulus:** alpha-blended, depth-tested, with the planet-shadow term.
  - **Comet ribbons:** additive, with no depth write.

  All of these use the existing logarithmic depth. render still never imports imgui.
- **App.**
  - Add > "Belt..." dialog.
  - Inspector sections for Belt, Rings and Comet.
  - The Bodies menu lists belts under their parent.
  - Settings > Rendering gets three show/hide toggles: "Belts", "Rings" and "Comet tails".
- **Physical defaults.**
  - Belt rocks are drawn at a fixed small pixel size, from 1 px up to about 3 px when close.
  - A comet's coma radius is at least 8 px on screen, so it is visible.
  - The ion tail is up to 0.3 × r_star_distance long, capped at 1e11 m.

## Risks for the builder

- **The primary of a circumbinary planet.** `hierarchy.find_primary` may pick one star, and the choice may flip between them. That would draw a wild orbit line and move belt or orbit references around. Decide and test a sensible rule, such as the pair's barycentre or the heavier star, without changing single-star behaviour.
- **Belts when the parent's mass changes.** If the parent's mu changes, for example after a merge, regenerate or rescale the belt.
- **Transparency ordering.** Rings, tails and belts are drawn after opaque bodies. Rings sort back-to-front per ring only.

## Decisions from the builder check (my calls, for the owner to check)

1. **Where belts live.**
   - Belts live on `World` as `world.belts`.
   - `World.copy` carries them. The predictor's copy drops them, because it doesn't need them.
   - Belts serialize into the scenario TOML, so Save, Open and Reset (which reloads the TOML snapshot) all keep them. There is no undo system to integrate with.
2. **Time.**
   - `t` is `world.time` in float64. The mean anomaly is `(M0 + n·t) mod 2π`, computed in float64.
   - At very high warp the rocks blur into a band. That is accepted, with no clamping.
3. **Belt elements.**
   - Each belt keeps its own `mu`, captured from the parent at creation.
   - When the parent's mu changes by more than 1e-9 relative, after a merge, the belt re-epochs: `M0` is adjusted so positions stay continuous.
4. **Circumbinary bodies.**
   - **Belt parents.** A belt's parent may be one body or a pair: `parent = ["Star A", "Star B"]`. A pair means the pair's barycentre, with the two mus summed.
   - **Orbit lines and Inspector elements.** A body orbiting outside a tight binary uses the same barycentre-and-summed-mu reference. "Outside a tight binary" means: its primary P has a massive companion Q whose primary is P, or P's primary is Q, and the body's distance to P is more than 3 × |P − Q|.
   - **What stays unchanged.** `find_primary` keeps returning a real Body for the hierarchy and menus: the heavier star, with ties going to the lower id. No virtual node is added.
5. **Belt identity.**
   - Belt ids are their own id space.
   - The app gets a separate `selected_belt: int | None`, and selecting a belt clears the body selection.
   - Viewport picking never returns belts.
   - If the parent is removed, the belt is removed with a Notice.
   - If the parent is absorbed in a merge, the belt re-parents to the absorber.
6. **Lighting with several stars, or none.**
   - Rocks and rings are shaded by every light, using the existing select_lights (up to 4).
   - The planet's shadow on its rings is tested for every light.
   - A comet's ion tail points away from the flux-weighted (L/r²) sum of the star directions, so it never flips abruptly between stars.
   - With no star, rings and belts draw with ambient light only. Comets draw their coma but no tails.
7. **Ring plane.**
   - The ring plane is the body's fixed `pole` (from 4A, with its frame-based default). There is no precession.
   - `saturn.toml` sets Saturn's real pole (RA 40.59°, Dec 83.54°, converted into the scenario frame).
8. **Precision.**
   - Belt and tail vertices are made camera-relative by subtracting the renderer's floating origin in float64, then converted to float32.
   - The belt VBO is refreshed every frame. That is 20,000 × 3 float32, about 240 KB.
9. **Performance acceptance.**
   - The automated test is a CPU microbenchmark: `belt_positions` for 20,000 rocks, best of 5, must be under 10 ms. That is a coarse bound with headroom; the target is 3 ms, and the real number is recorded.
   - Kepler is solved with a fixed 6 Newton iterations from E0 = M + e·sin M, which reaches 1e-12 for e ≤ 0.3.
   - On-GPU cost is checked by hand.
10. **Validation.**
    - `Belt` raises ValueError when:
      - `inner <= 0` or `inner >= outer`;
      - `count` is outside 1..20,000;
      - `max_e` is outside [0, 0.3];
      - `spread` or `tilt` is outside [0°, 90°] or [0°, 180°] respectively;
      - anything is non-finite.
    - A scenario whose belts total more than 50,000 rocks fails to load with a ScenarioError. The Add Belt dialog refuses with a message.
    - On rings, `inner` must be at least the body's radius and less than `outer`, and `opacity` must be in [0, 1].

## Left to the planner

The task split, the shader details, the exact banding function, and the UI layout within existing patterns.
