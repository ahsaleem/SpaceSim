# Phase 4A: Drag and J2 for real satellites (short design)

Status: approved by the owner on 2026-12-17 ("get started on 4A"). This is the first part of Phase 4. 4B (celestial zoo) and 4C (black hole lensing) get their own designs later.

## Intent

Satellites imported from TLEs (Phase 3B) currently follow plain point-mass gravity. Within a day they drift hundreds of km from where they really are, mostly because Earth's equatorial bulge (J2) swings their orbital planes about 5 degrees a day. The owner's bar is "mostly realistic; slightly inaccurate is fine". Goal: an imported LEO satellite stays near its real track for days, and low orbits decay.

## Goals

- **J2 oblateness.** Any body can have a `j2` coefficient and a pole direction. Every body near it feels the J2 acceleration, not only satellites; Earth's J2 on the Moon is real but tiny, and the cost is O(N × oblate bodies).
- **Atmospheric drag** on test particles (satellites and asteroids) inside a body that has an atmosphere.
  - Density comes from a static piecewise-exponential table (Vallado, Table 8-4, 0–1000 km). There is no solar-activity model.
  - The air co-rotates with the planet's spin about its pole, using `rotation_period`.
  - Each craft has a drag coefficient `drag = Cd·A/m` in m²/kg.
- **TLE import sets `drag` from B\*:** `Cd·A/m = 2·B* / 0.15696615` (B\* in 1/earth-radii). When B\* ≤ 0 or non-finite, use a default of 0.01 m²/kg.
- **Earth ships with Earth's values:** J2 = 1.08263e-3, an atmosphere, and its pole. In equatorial scenarios the pole is +z. In ecliptic scenarios it is the +z axis rotated by obliquity. This applies to the Earth in the bundled scenarios, the Add-body Earth preset, and new-simulation templates.
- **One switch per scenario:** scenario key `perturbations` (default `true`), shown as the Settings checkbox "Drag and J2". With it off, the sim is plain N-body again.
- **Same forces in the predictor:** the predicted path (Task 7 of 3B) uses the same forces, so the path stays honest.

## Non-goals

- Solar activity, higher harmonics (J3+), solar radiation pressure, and third-body tides beyond what N-body already gives.
- Drag on massive bodies.
- Re-entry effects beyond the existing impact or collision handling.

## Anti-goals

- A perceptible frame-rate hit with 1,000 imported satellites. The perturbations are vectorised and skip far-away bodies.
- Breaking existing scenarios or tests. A body without `j2` or an atmosphere behaves exactly as before.

## Approaches

The owner picked 4A first, ahead of the visual work.

| Approach | What it means | Decision |
|---|---|---|
| A: Perturbing accelerations in the force function | Add J2 and drag next to gravity, so integrators, substeps, burns and the predictor all inherit them. | **Chosen.** |
| B: Propagate imported satellites with SGP4 directly | Positions would be exact, but those satellites would no longer feel burns, the Moon, or user edits. That breaks the sim's "everything is N-body" model. | Rejected. |
| C: Analytic secular corrections | Precess the orbit elements each frame instead of computing forces. Cheap, but wrong for burns and eccentric orbits, and it fights the integrator. | Rejected. |

## The how (builder's calls, stated)

- **Where it plugs in.** A `core/perturbations.py` module adds J2 and drag terms to the accelerations computed in `core/integrators.py`.
  - Drag depends on velocity, so the kick uses the velocity at that kick. Leapfrog loses exact time symmetry for drag-affected bodies, which is acceptable.
  - The adaptive `next_dt` should also cap dt by the drag timescale |v|/|a_drag| when drag is large.
- **New fields.**
  - `Body`: `j2: float = 0.0`, `pole: tuple | None` (None means +z of the scenario frame), `atmosphere: bool = False`, `drag: float = 0.0`.
  - Scenario keys: `j2`, `pole`, `atmosphere`, `drag`, and top-level `perturbations`.
  - Each field round-trips through save and load.
- **Inspector.**
  - Satellites and asteroids get a "Drag (Cd*A/m)" field.
  - Planets get "J2" and an "Atmosphere" checkbox.
  - All typed fields go through `parse_quantity`, and NaN, inf or negative values are rejected.
- **Validation (the definition of done).**
  - An analytic J2 check: the ISS-like orbit's nodal regression matches −(3/2)·n·J2·(R/p)²·cos i within 2 %.
  - Drag decays a 300 km circular orbit, while a 2,000 km orbit is untouched.
  - A comparison against SGP4: the ISS fixture propagated 3 days with perturbations stays at least 10× closer to the SGP4 position than with perturbations off. The plan measures the absolute numbers and records them.

## Left to the planner

Task split, file layout inside core, the exact density table entries, and how `next_dt` folds in the drag timescale.
