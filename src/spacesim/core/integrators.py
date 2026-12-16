"""Time integrators. Leapfrog (kick-drift-kick) is symplectic: energy error stays bounded."""

from spacesim.core.gravity import accelerations
from spacesim.core.world import World


def leapfrog(world: World, dt: float, softening: float = 0.0) -> None:
    """Advance pos/vel by dt in place. Does not touch world.time (Simulation.step does)."""
    mu, massive = world.mu, world.massive
    acc = world.acc_cache
    if acc is None or acc.shape != world.pos.shape:
        acc = accelerations(world.pos, mu, massive, softening)
    world.vel += 0.5 * dt * acc
    world.pos += dt * world.vel
    acc = accelerations(world.pos, mu, massive, softening)
    world.vel += 0.5 * dt * acc
    world.acc_cache = acc
