"""Headless runner: python -m spacesim run scenarios/earth_moon.toml --days 30"""

import argparse
import math
import sys

import numpy as np

from spacesim.core.collisions import CollisionEvent
from spacesim.core.hierarchy import orbit_reference, osculating_elements
from spacesim.core.maneuvers import BurnEvent
from spacesim.core.scenario import ScenarioError, load_scenario
from spacesim.core.units import DAY, KM

FRAME_SECONDS = 1 / 60


def _report(sim) -> None:
    w = sim.world
    print(f"{'body':<16} {'primary':<12} {'distance km':>16} {'e':>8} {'period d':>12}")
    for row, body in enumerate(w.bodies):
        result = osculating_elements(w, body.id)
        if result is None:
            print(f"{body.name:<16} {'-':<12} {'-':>16} {'-':>8} {'-':>12}")
            continue
        primary_id, el = result
        primary = w.get(primary_id)
        distance = np.linalg.norm(w.pos[row] - w.pos[w.index_of(primary_id)]) / KM
        period = el.period(orbit_reference(w, body.id)[2]) / DAY
        period_txt = "inf" if math.isinf(period) else f"{period:.3f}"
        print(f"{body.name:<16} {primary.name:<12} {distance:>16,.0f} {el.e:>8.4f} {period_txt:>12}")


def _run(args: argparse.Namespace) -> int:
    try:
        sim = load_scenario(args.path).simulation
    except (ScenarioError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    sim.time_warp = args.warp
    sim.paused = False  # nobody is here to press Play
    sim.pause_before_burn = False
    e0 = sim.total_energy()
    end = args.days * DAY
    while sim.world.time < end:
        sim.advance(FRAME_SECONDS)
    _report(sim)
    collisions = sum(isinstance(e, CollisionEvent) for e in sim.events)
    burns = sum(isinstance(e, BurnEvent) for e in sim.events)
    print(f"collisions: {collisions}")
    print(f"burns: {burns}")
    drift = (sim.total_energy() - e0) / abs(e0) if e0 else 0.0
    print(f"energy drift: {drift:.2e}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="spacesim-cli", description="Run a scenario headless.")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="advance a scenario and print the resulting orbits")
    run.add_argument("path")
    run.add_argument("--days", type=float, default=1.0, help="simulated days (default 1)")
    run.add_argument("--warp", type=float, default=1e5, help="time warp (default 1e5)")
    args = parser.parse_args(argv)
    return _run(args)


if __name__ == "__main__":
    sys.exit(main())
