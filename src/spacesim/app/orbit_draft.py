"""State behind the orbit editor: elliptical elements with coupled limits (no imgui, no GL)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from spacesim.app.format import format_distance
from spacesim.core.bodies import Body, BodyKind, schwarzschild_radius
from spacesim.core.hierarchy import soi_radius
from spacesim.core.kepler import OrbitalElements
from spacesim.core.units import G, parse_quantity
from spacesim.core.world import World

MAX_E = 0.99
TWO_PI = 2 * math.pi

_LABELS = {
    "a": "Semi-major axis",
    "e": "Eccentricity",
    "i": "Inclination",
    "raan": "RAAN",
    "argp": "Argument of periapsis",
    "nu": "True anomaly",
}
_ANGLES = ("i", "raan", "argp", "nu")


def _clear_radius(body: Body) -> float:
    """Closest allowed distance from a body's centre: its surface, or 3 r_s for a black hole."""
    if body.kind is BodyKind.BLACK_HOLE:
        return 3 * schwarzschild_radius(body.mass)
    return body.radius


@dataclass
class OrbitDraft:
    parent_id: int
    body_id: int | None  # None while adding a new body
    mu: float
    parent_radius: float  # closest allowed periapsis: surface, or 3 r_s for a black hole
    soi: float
    a: float
    e: float
    i: float
    raan: float
    argp: float
    nu: float
    error: str = ""
    above_isco: bool = False  # parent is a black hole: altitudes are above 3 r_s, not a surface
    # set for a body orbiting both bodies of a binary: the orbit is about the barycentre of
    # parent and partner, mu sums all three, and parent_radius clears both bodies' surfaces
    partner_id: int | None = None

    @classmethod
    def for_parent(
        cls,
        world: World,
        parent_id: int,
        body_mass: float,
        el: OrbitalElements | None = None,
        body_id: int | None = None,
        partner_id: int | None = None,
    ) -> OrbitDraft:
        parent = world.get(parent_id)
        radius = _clear_radius(parent)
        mass = parent.mass + body_mass
        if partner_id is not None:  # orbit the pair's barycentre: clear both bodies' paths
            members = [parent, world.get(partner_id)]
            rows = [world.index_of(m.id) for m in members]
            masses = np.array([m.mass for m in members])
            centre = (world.pos[rows] * masses[:, None]).sum(axis=0) / masses.sum()
            radius = max(
                float(np.linalg.norm(world.pos[row] - centre)) + _clear_radius(m)
                for row, m in zip(rows, members, strict=True)
            )
            mass += members[1].mass
        draft = cls(
            parent_id=parent_id,
            body_id=body_id,
            mu=G * mass,
            parent_radius=radius,
            soi=soi_radius(world, parent_id),
            a=2 * radius,
            e=0.0,
            i=0.0,
            raan=0.0,
            argp=0.0,
            nu=0.0,
            above_isco=parent.kind is BodyKind.BLACK_HOLE and partner_id is None,
            partner_id=partner_id,
        )
        if el is not None and not el.is_open:
            draft.a, draft.e = el.a, el.e
            draft.i, draft.raan, draft.argp, draft.nu = el.i, el.raan, el.argp, el.nu
            draft.set_e(draft.e)
            draft.set_a(draft.a)
            for name in _ANGLES:
                draft.set_angle(name, getattr(draft, name))
        return draft

    # --- limits -------------------------------------------------------------------------------

    def min_a(self) -> float:
        return self.parent_radius / (1 - self.e)

    def max_e(self) -> float:
        return max(0.0, min(MAX_E, 1 - self.parent_radius / self.a))

    # --- setters (each returns "was clamped") -------------------------------------------------

    def set_a(self, a: float) -> bool:
        if not math.isfinite(a):
            return True
        clamped = max(a, self.min_a())
        self.a = clamped
        return clamped != a

    def set_e(self, e: float) -> bool:
        if not math.isfinite(e):
            return True
        clamped = min(max(e, 0.0), self.max_e())
        self.e = clamped
        return clamped != e

    def set_angle(self, name: str, value: float) -> bool:
        if name not in _ANGLES:
            raise KeyError(name)
        if not math.isfinite(value):
            return True
        if name == "i":
            clamped = min(max(value, 0.0), math.pi)
            self.i = clamped
            return clamped != value
        wrapped = value % TWO_PI
        setattr(self, name, 0.0 if wrapped >= TWO_PI else wrapped)
        return False

    def _set_apsides(self, rp: float, ra: float) -> None:
        self.a = (rp + ra) / 2
        self.e = (ra - rp) / (ra + rp)

    def set_periapsis(self, r: float) -> bool:
        """Move periapsis, keeping apoapsis."""
        if not math.isfinite(r):
            return True
        ra = self.a * (1 + self.e)
        lo = max(self.parent_radius, ra * (1 - MAX_E) / (1 + MAX_E))
        clamped = min(max(r, lo), ra)
        self._set_apsides(clamped, ra)
        return clamped != r

    def set_apoapsis(self, r: float) -> bool:
        """Move apoapsis, keeping periapsis."""
        if not math.isfinite(r):
            return True
        rp = self.a * (1 - self.e)
        clamped = min(max(r, rp), rp * (1 + MAX_E) / (1 - MAX_E))
        self._set_apsides(rp, clamped)
        return clamped != r

    def field_text(self, name: str) -> str:
        """The editable text of field ``name``; always parses back through ``set_field_text``."""
        if name == "a":
            return format_distance(self.a).replace(",", "")  # no digit grouping in editable text
        if name == "e":
            return f"{self.e:.4g}"
        return f"{math.degrees(getattr(self, name)):.4g}"

    def set_field_text(self, name: str, text: str) -> bool:
        """Parse a typed value (with units) into field ``name``; report problems in ``error``.

        Returns False when the text could not be used at all (nothing changed)."""
        label = _LABELS[name]
        try:
            if name == "e":
                value = float(text.strip())
            else:
                value = parse_quantity(text, "km" if name == "a" else "deg")
        except ValueError as exc:
            self.error = f"{label}: {exc}"
            return False
        if not math.isfinite(value):
            self.error = f"{label}: value must be finite"
            return False
        if name == "a" and value <= 0:
            self.error = f"{label}: must be positive"
            return False
        self.error = ""
        if name == "a":
            clamped = self.set_a(value)
            shown = format_distance(self.a)
        elif name == "e":
            clamped = self.set_e(value)
            shown = f"{self.e:.4g}"
        else:
            clamped = self.set_angle(name, value)
            shown = f"{math.degrees(self.i):.4g} deg"
        if clamped:
            self.error = f"{label} limited to {shown}"
        return True

    # --- readouts -----------------------------------------------------------------------------

    @property
    def periapsis(self) -> float:
        return self.a * (1 - self.e)

    @property
    def apoapsis(self) -> float:
        return self.a * (1 + self.e)

    @property
    def periapsis_altitude(self) -> float:
        return self.periapsis - self.parent_radius

    @property
    def apoapsis_altitude(self) -> float:
        return self.apoapsis - self.parent_radius

    @property
    def period(self) -> float:
        return TWO_PI * math.sqrt(self.a**3 / self.mu)

    def _speed_at(self, r: float) -> float:
        return math.sqrt(self.mu * (2 / r - 1 / self.a))

    @property
    def speed_at_periapsis(self) -> float:
        return self._speed_at(self.periapsis)

    @property
    def speed_at_apoapsis(self) -> float:
        return self._speed_at(self.apoapsis)

    @property
    def escapes(self) -> bool:
        return self.apoapsis > self.soi

    def elements(self) -> OrbitalElements:
        return OrbitalElements.from_a(self.a, self.e, self.i, self.raan, self.argp, self.nu)

    def is_valid_in(self, world: World) -> bool:
        ids = {b.id for b in world.bodies}
        if self.parent_id not in ids:
            return False
        if self.partner_id is not None and self.partner_id not in ids:
            return False
        if self.body_id is not None and self.body_id not in ids:
            return False
        return world.get(self.parent_id).is_massive
