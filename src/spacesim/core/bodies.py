"""Body metadata. Positions and velocities live on World, not here."""

import math
from dataclasses import dataclass, field
from enum import StrEnum

from spacesim.core.propulsion import Engine, Maneuver
from spacesim.core.units import C, G


class BodyKind(StrEnum):
    STAR = "star"
    PLANET = "planet"
    MOON = "moon"
    SATELLITE = "satellite"
    ASTEROID = "asteroid"
    BLACK_HOLE = "black_hole"


# Pulled by gravity but too light to pull back: excluded as gravity sources.
TEST_PARTICLE_KINDS = frozenset({BodyKind.SATELLITE, BodyKind.ASTEROID})


EARTH_J2 = 1.08263e-3
MAX_DRAG = 100.0  # m^2/kg
MAX_J2 = 0.1


@dataclass(frozen=True)
class Rings:
    """A flat ring system in the body's equatorial plane. inner/outer are in metres from its centre."""

    inner: float
    outer: float
    color: tuple[float, float, float] = (0.85, 0.8, 0.7)
    opacity: float = 0.8

    def __post_init__(self) -> None:
        if not (math.isfinite(self.inner) and math.isfinite(self.outer) and 0 < self.inner < self.outer):
            raise ValueError(f"rings: need 0 < inner < outer, got {self.inner}, {self.outer}")
        color = tuple(float(c) for c in self.color)
        if len(color) != 3 or not all(math.isfinite(c) and 0.0 <= c <= 1.0 for c in color):
            raise ValueError(f"rings: color must be three values in [0, 1], got {self.color}")
        object.__setattr__(self, "color", color)
        if not (math.isfinite(self.opacity) and 0.0 <= self.opacity <= 1.0):
            raise ValueError(f"rings: opacity must be in [0, 1], got {self.opacity}")


def schwarzschild_radius(mass: float) -> float:
    return 2 * G * mass / C**2


@dataclass
class Body:
    name: str
    kind: BodyKind
    mass: float  # kg
    radius: float = 0.0  # m
    parent_id: int | None = None
    color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    texture: str | None = None
    rotation_period: float = 0.0  # s; 0 = does not spin
    emits_light: bool = False
    id: int = -1  # assigned by World.add
    engine: Engine | None = None
    maneuvers: list[Maneuver] = field(default_factory=list)  # sorted by time
    j2: float = 0.0  # oblateness coefficient, dimensionless
    pole: tuple[float, float, float] = (0.0, 0.0, 1.0)  # spin axis, normalised on creation
    atmosphere: bool = False  # exerts drag on test particles
    drag: float = 0.0  # Cd*A/m in m^2/kg; used when this body is a test particle
    rings: Rings | None = None
    comet: bool = False  # draws a tail pointing away from the nearest star

    def __post_init__(self) -> None:
        self.kind = BodyKind(self.kind)
        if self.mass < 0:
            raise ValueError(f"body '{self.name}': mass must be >= 0, got {self.mass}")
        if self.radius < 0:
            raise ValueError(f"body '{self.name}': radius must be >= 0, got {self.radius}")
        if self.kind is BodyKind.BLACK_HOLE and self.radius <= 0:
            self.radius = schwarzschild_radius(self.mass)
        if self.engine is not None:
            if self.kind not in TEST_PARTICLE_KINDS:
                raise ValueError(f"body '{self.name}': only satellites and asteroids can have an engine")
            if self.engine.propellant >= self.mass:
                raise ValueError(f"body '{self.name}': propellant must be less than the body's mass")
        if not (math.isfinite(self.j2) and 0.0 <= self.j2 < MAX_J2):
            raise ValueError(f"body '{self.name}': j2 must be in [0, {MAX_J2}), got {self.j2}")
        if not (math.isfinite(self.drag) and 0.0 <= self.drag <= MAX_DRAG):
            raise ValueError(f"body '{self.name}': drag must be in [0, {MAX_DRAG:g}] m^2/kg, got {self.drag}")
        if self.rings is not None and self.rings.inner < self.radius:
            raise ValueError(
                f"body '{self.name}': rings inner radius {self.rings.inner:g} m is inside the "
                f"body (radius {self.radius:g} m)"
            )
        if self.comet and self.kind not in TEST_PARTICLE_KINDS:
            raise ValueError(f"body '{self.name}': only satellites and asteroids can be comets")
        pole = tuple(float(c) for c in self.pole)
        norm = math.hypot(*pole) if len(pole) == 3 and all(map(math.isfinite, pole)) else 0.0
        if norm == 0.0:
            raise ValueError(f"body '{self.name}': pole must be a finite, non-zero 3-vector, got {self.pole}")
        self.pole = (pole[0] / norm, pole[1] / norm, pole[2] / norm)
        self.maneuvers = sorted(self.maneuvers, key=lambda m: m.time)

    @property
    def mu(self) -> float:
        return G * self.mass

    @property
    def is_massive(self) -> bool:
        return self.kind not in TEST_PARTICLE_KINDS and self.mass > 0
