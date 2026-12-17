"""Time integrators. Leapfrog (kick-drift-kick) is symplectic: energy error stays bounded."""

import numpy as np

from spacesim.core.gravity import accelerations
from spacesim.core.perturbations import perturbation_accelerations
from spacesim.core.world import World


def _total_acc(world: World, softening: float, perturb: bool) -> np.ndarray:
    acc = accelerations(world.pos, world.mu, world.massive, softening)
    if perturb:
        acc = acc + perturbation_accelerations(world, world.pos, world.vel)
    return acc


def leapfrog(world: World, dt: float, softening: float = 0.0, perturb: bool = False) -> None:
    """Advance pos/vel by dt in place. Does not touch world.time (Simulation.step does).

    With perturb, each kick adds J2 and drag; the closing kick evaluates drag at the half-kicked
    velocity (drag depends on velocity, so this is the usual explicit approximation).
    """
    acc = world.acc_cache
    if acc is None or acc.shape != world.pos.shape:
        acc = _total_acc(world, softening, perturb)
    world.vel += 0.5 * dt * acc
    world.pos += dt * world.vel
    acc = _total_acc(world, softening, perturb)
    world.vel += 0.5 * dt * acc
    world.acc_cache = acc
