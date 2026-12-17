"""Add-body presets and draft: kind defaults, default parent and orbit (no imgui, no GL)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from spacesim.app.orbit_draft import OrbitDraft
from spacesim.app.session import CentralBody, unique_name
from spacesim.app.state import AppState
from spacesim.core.bodies import EARTH_J2, Body, BodyKind, schwarzschild_radius
from spacesim.core.kepler import OrbitalElements, state_to_elements
from spacesim.core.units import AU, M_EARTH, M_MOON, M_SUN, G, parse_quantity
from spacesim.core.world import World

MASS_UNITS = {"kg": 1.0, "Earth masses": M_EARTH, "Moon masses": M_MOON, "Sun masses": M_SUN}
RADIUS_UNITS = {"m": 1.0, "km": 1e3, "Earth radii": 6.371e6, "Sun radii": 6.957e8}

SATELLITE_ALTITUDE = 400e3  # m
OUTSIDE_CHILDREN_FACTOR = 1.5
MOON_PARENT_RADII = 30.0
ASTEROID_A = 2.7 * AU
MIN_DEFAULT_A = 1.0  # m, floor for the default orbit of a massless-radius parent
FREE_OFFSET_RADII = 4.0  # free placement starts this many target radii from the camera target
FREE_OFFSET_DEFAULT = 1e7  # m, with no camera target


@dataclass(frozen=True)
class KindDefaults:
    mass: float
    radius: float  # 0 = Schwarzschild radius (black hole)
    color: tuple[float, float, float]


KIND_DEFAULTS: dict[BodyKind, KindDefaults] = {
    BodyKind.PLANET: KindDefaults(M_EARTH, 6.371e6, (0.35, 0.55, 0.9)),
    BodyKind.MOON: KindDefaults(M_MOON, 1.7374e6, (0.75, 0.75, 0.75)),
    BodyKind.SATELLITE: KindDefaults(1000.0, 5.0, (0.9, 0.9, 0.9)),
    BodyKind.ASTEROID: KindDefaults(1e15, 5e3, (0.6, 0.5, 0.45)),
    BodyKind.STAR: KindDefaults(M_SUN, 6.957e8, (1.0, 0.9, 0.6)),
    BodyKind.BLACK_HOLE: KindDefaults(10 * M_SUN, 0.0, (0.1, 0.1, 0.1)),
}

_BASE_NAMES = {
    BodyKind.PLANET: "Planet",
    BodyKind.MOON: "Moon",
    BodyKind.SATELLITE: "Satellite",
    BodyKind.ASTEROID: "Asteroid",
    BodyKind.STAR: "Star",
    BodyKind.BLACK_HOLE: "Black hole",
}


def _massive(world: World) -> list[Body]:
    return [b for b in world.bodies if b.is_massive]


def default_parent(world: World, kind: BodyKind, selected_id: int | None) -> int | None:
    """The body a new `kind` should orbit by default, or None to place it freely."""
    if kind in (BodyKind.STAR, BodyKind.BLACK_HOLE):
        return None
    massive = _massive(world)
    if not massive:
        return None
    selected = world.get(selected_id) if selected_id in {b.id for b in world.bodies} else None
    first_planet = next((b for b in massive if b.kind is BodyKind.PLANET), None)
    if kind is BodyKind.MOON:
        if selected is not None and selected.kind is BodyKind.PLANET:
            return selected.id
        if first_planet is not None:
            return first_planet.id
    elif kind is BodyKind.SATELLITE:
        if selected is not None and selected.is_massive:
            return selected.id
        if first_planet is not None:
            return first_planet.id
    else:  # PLANET, ASTEROID
        stars = [b for b in massive if b.kind is BodyKind.STAR]
        if stars:
            return max(stars, key=lambda b: b.mass).id
    return max(massive, key=lambda b: b.mass).id


def _largest_child_apoapsis(world: World, parent_id: int) -> float | None:
    parent = world.get(parent_id)
    pi = world.index_of(parent_id)
    best = None
    for child in world.bodies:
        if child.parent_id != parent_id:
            continue
        ci = world.index_of(child.id)
        mu = G * (parent.mass + child.mass)
        el = state_to_elements(mu, world.pos[ci] - world.pos[pi], world.vel[ci] - world.vel[pi])
        if el.is_open:
            continue
        best = el.apoapsis if best is None else max(best, el.apoapsis)
    return best


def default_orbit(world: World, parent_id: int, kind: BodyKind) -> OrbitalElements:
    """A circular starting orbit around `parent_id` that suits `kind`."""
    parent = world.get(parent_id)
    if kind is BodyKind.SATELLITE:
        a = parent.radius + SATELLITE_ALTITUDE
    elif kind is BodyKind.ASTEROID:
        a = ASTEROID_A
    else:
        outer = _largest_child_apoapsis(world, parent_id)
        if outer is not None:
            a = OUTSIDE_CHILDREN_FACTOR * outer
        elif kind is BodyKind.MOON:
            a = MOON_PARENT_RADII * parent.radius
        else:
            a = AU
    if not a > 0:  # a zero-radius parent has no size to scale from: start just outside 3 r_s
        a = max(3 * schwarzschild_radius(parent.mass), MIN_DEFAULT_A)
    return OrbitalElements.from_a(a, 0.0)


_DISPLAY_UNITS = {
    BodyKind.PLANET: ("Earth masses", "Earth radii"),
    BodyKind.MOON: ("Moon masses", "km"),
    BodyKind.SATELLITE: ("kg", "m"),
    BodyKind.ASTEROID: ("kg", "km"),
    BodyKind.STAR: ("Sun masses", "Sun radii"),
    BodyKind.BLACK_HOLE: ("Sun masses", "km"),
}


def display_units(kind: BodyKind) -> tuple[str, str]:
    """(mass unit, radius unit) keys of MASS_UNITS / RADIUS_UNITS shown first for `kind`."""
    return _DISPLAY_UNITS[kind]


def parse_vector(texts: list[str], default_unit: str) -> np.ndarray:
    """SI vector from three strings, each a number in `default_unit` or with its own unit."""
    return np.array([parse_quantity(t, default_unit) for t in texts])


def parse_amount(text: str, units: dict[str, float], unit: str, si_unit: str) -> float:
    """SI value of `text`: a bare number is read in `unit` (a key of `units`), else a quantity
    with its own unit ("5 km"). Raises ValueError."""
    try:
        number = float(text)
    except ValueError:
        return parse_quantity(text, si_unit)
    if not math.isfinite(number):
        raise ValueError(f"{text!r} must be a finite number")
    return number * units[unit]


@dataclass
class AddBodyDraft:
    name: str
    kind: BodyKind
    mass: float
    radius: float
    color: tuple[float, float, float]
    texture: str | None = None
    rotation_period: float = 0.0
    parent_id: int | None = None
    orbit: OrbitDraft | None = None
    free_pos: np.ndarray = field(default_factory=lambda: np.zeros(3))
    free_vel: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @classmethod
    def new(cls, state: AppState, kind: BodyKind) -> AddBodyDraft:
        draft = cls("", kind, 0.0, 0.0, (1.0, 1.0, 1.0))
        draft.set_kind(state, kind)
        return draft

    def set_kind(self, state: AppState, kind: BodyKind) -> None:
        """Refill name, mass, radius, colour, parent and orbit with the defaults of `kind`."""
        world = state.scenario.simulation.world
        d = KIND_DEFAULTS[kind]
        self.kind = kind
        self.name = unique_name(world, _BASE_NAMES[kind])
        self.mass, self.radius, self.color = d.mass, d.radius, d.color
        self.free_pos = self._default_free_pos(state)
        self.free_vel = np.zeros(3)
        self.parent_id = default_parent(world, kind, state.selected_id)
        self.orbit = None
        if self.parent_id is not None:
            self.orbit = OrbitDraft.for_parent(
                world, self.parent_id, self.mass, default_orbit(world, self.parent_id, kind)
            )

    def set_parent(self, state: AppState, parent_id: int | None) -> None:
        """Orbit `parent_id` (default orbit for the kind), or None to place freely."""
        world = state.scenario.simulation.world
        self.parent_id = parent_id
        self.orbit = None
        if parent_id is not None:
            self.orbit = OrbitDraft.for_parent(
                world, parent_id, self.mass, default_orbit(world, parent_id, self.kind)
            )

    def _parent_valid(self, world: World) -> bool:
        return any(b.id == self.parent_id and b.is_massive for b in world.bodies)

    def ensure_parent(self, state: AppState) -> bool:
        """Re-default the parent if it was removed meanwhile. True if the draft was changed."""
        world = state.scenario.simulation.world
        if self.parent_id is None or self._parent_valid(world):
            return False
        self.set_parent(state, default_parent(world, self.kind, state.selected_id))
        return True

    def refresh_orbit(self, state: AppState) -> None:
        """Rebuild the orbit draft after the body mass changed, keeping its elements."""
        if self.orbit is not None and self.parent_id is not None:
            world = state.scenario.simulation.world
            if not self._parent_valid(world):
                return  # the parent is gone: validate() reports it and ensure_parent() replaces it
            self.orbit = OrbitDraft.for_parent(
                world, self.parent_id, self.mass, self.orbit.elements()
            )

    @staticmethod
    def _default_free_pos(state: AppState) -> np.ndarray:
        world = state.scenario.simulation.world
        tid = state.camera.target_id
        if tid in {b.id for b in world.bodies}:
            return np.array([FREE_OFFSET_RADII * max(world.get(tid).radius, 1.0), 0.0, 0.0])
        return np.array([FREE_OFFSET_DEFAULT, 0.0, 0.0])

    def validate(self, state: AppState) -> str:
        """Why the draft cannot be added yet, or ""."""
        world = state.scenario.simulation.world
        if not self.name.strip():
            return "Name is required"
        if world.find(self.name.strip()) is not None:
            return f"The name '{self.name.strip()}' is already used"
        if not self.mass > 0:
            return "Mass must be positive"
        if self.radius < 0:
            return "Radius cannot be negative"
        if self.kind is not BodyKind.BLACK_HOLE and self.radius <= 0:
            return "Radius must be positive"
        if self.parent_id is not None:
            if self.orbit is None or not self.orbit.is_valid_in(world):
                return "The parent can no longer be orbited"
            if self.orbit.error:
                return self.orbit.error
        return ""

    def build_body(self) -> Body:
        return Body(
            self.name.strip(),
            self.kind,
            self.mass,
            self.radius,
            color=self.color,
            texture=self.texture,
            rotation_period=self.rotation_period,
            emits_light=self.kind is BodyKind.STAR,
        )


def parse_day_length(text: str) -> float:
    """Day length in seconds: a bare number is days, or give a unit ("24 h"). 0 = no spin.

    Raises ValueError starting with "Day length"."""
    try:
        seconds = parse_quantity(text, "d")
    except ValueError as err:
        raise ValueError(f"Day length: {err}") from None
    if seconds < 0:
        raise ValueError("Day length cannot be negative")
    return seconds


_PHYSICS_MESSAGES = {"j2": "J2 must be a number", "drag": "Drag must be a number in m^2/kg"}
DRAG_UNIT = "m^2/kg"


def parse_physics_value(field_name: str, text: str) -> float:
    """A J2 or drag value typed in the Inspector; drag may end in "m^2/kg".

    Raises ValueError with a readable message (range checks are left to set_physics)."""
    text = text.strip()
    if field_name == "drag" and text.endswith(DRAG_UNIT):
        text = text[: -len(DRAG_UNIT)].strip()
    try:
        number = float(text)
    except ValueError:
        number = math.nan
    if not math.isfinite(number):
        raise ValueError(_PHYSICS_MESSAGES[field_name])
    return number


@dataclass
class FieldErrors:
    """One error slot per typed field, so a good field never hides a bad one."""

    errors: dict[str, str] = field(default_factory=dict)

    def set(self, name: str, message: str) -> None:
        if message:
            self.errors[name] = message
        else:
            self.errors.pop(name, None)

    def first(self) -> str:
        return next(iter(self.errors.values()), "")


def central_from_text(
    name: str,
    mass_text: str,
    mass_unit: str,
    radius_text: str,
    radius_unit: str,
    day_text: str,
    texture: str | None,
) -> CentralBody:
    """The New simulation dialog's Single planet fields as SI. Raises ValueError naming the field.

    Day length is read in days unless it carries a unit; 0 means no spin.
    """
    name = name.strip()
    if not name:
        raise ValueError("planet name must not be empty")
    try:
        mass = parse_amount(mass_text, MASS_UNITS, mass_unit, "kg")
        radius = parse_amount(radius_text, RADIUS_UNITS, radius_unit, "m")
        day = parse_day_length(day_text)
    except ValueError as err:
        raise ValueError(f"planet: {err}") from None
    if not mass > 0:
        raise ValueError("planet mass must be > 0")
    if not radius > 0:
        raise ValueError("planet radius must be > 0")
    if day < 0:
        raise ValueError("day length must be >= 0")
    earth = name == "Earth"
    return CentralBody(
        name, mass, radius, day, texture, j2=EARTH_J2 if earth else 0.0, atmosphere=earth
    )
