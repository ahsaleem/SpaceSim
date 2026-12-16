"""Body metadata. Positions and velocities live on World, not here."""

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
        self.maneuvers = sorted(self.maneuvers, key=lambda m: m.time)

    @property
    def mu(self) -> float:
        return G * self.mass

    @property
    def is_massive(self) -> bool:
        return self.kind not in TEST_PARTICLE_KINDS and self.mass > 0
