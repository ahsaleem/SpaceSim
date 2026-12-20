"""Pure view-model of the body hierarchy: menu/tree nodes, Remove wording, Focus choices,
the Inspector's "Around" text."""

from __future__ import annotations

from dataclasses import dataclass, field

from spacesim.core.belts import Belt
from spacesim.core.bodies import BodyKind
from spacesim.core.hierarchy import circumbinary_pair
from spacesim.core.world import World

MENU_GROUP = 50  # more children than this are split into labelled groups of this size
_COUNTED_KINDS = (BodyKind.SATELLITE, BodyKind.ASTEROID)  # counted, not named, in messages


@dataclass
class Node:
    body_id: int
    name: str
    children: list[Node] = field(default_factory=list)


def tree(world: World) -> list[Node]:
    """Roots in row order; a body whose parent is missing is a root."""
    nodes = {b.id: Node(b.id, b.name) for b in world.bodies}
    roots: list[Node] = []
    for b in world.bodies:
        parent = nodes.get(b.parent_id) if b.parent_id is not None else None
        (parent.children if parent is not None else roots).append(nodes[b.id])
    return roots


def chunk_children(children: list[Node]) -> list[tuple[str, list[Node]]]:
    """One unnamed group, or groups of MENU_GROUP labelled "<first> … <last>"."""
    if len(children) <= MENU_GROUP:
        return [("", children)]
    groups = []
    for start in range(0, len(children), MENU_GROUP):
        group = children[start : start + MENU_GROUP]
        groups.append((f"{group[0].name} … {group[-1].name}", group))
    return groups


def _listing(world: World, child_ids: list[int]) -> str:
    named = [world.get(i).name for i in child_ids if world.get(i).kind not in _COUNTED_KINDS]
    parts = list(named)
    for kind in _COUNTED_KINDS:
        n = sum(1 for i in child_ids if world.get(i).kind is kind)
        if n:
            parts.append(f"{n} {kind}" + ("" if n == 1 else "s"))
    if len(parts) <= 2:
        return " and ".join(parts)
    return ", ".join(parts[:-1]) + f" and {parts[-1]}"


def remove_message(world: World, body_id: int) -> str:
    """The confirmation text; World.remove re-parents children to the removed body's parent."""
    body = world.get(body_id)
    kids = [c.id for c in world.children_of(body_id)]
    if not kids:
        return f"Remove {body.name}?"
    parent = world.get(body.parent_id) if body.parent_id in {b.id for b in world.bodies} else None
    fate = f"orbit {parent.name} instead" if parent is not None else "drift freely"
    return f"Remove {body.name}? {_listing(world, kids)} will {fate}."


def around_text(world: World, body_id: int, primary_id: int) -> str:
    """The Inspector's "Around" value: the primary, or "A + B" for a circumbinary orbit."""
    pair = circumbinary_pair(world, body_id)
    ids = pair if pair is not None else (primary_id,)
    return " + ".join(world.get(i).name for i in ids)


def focus_choices(world: World) -> list[tuple[int, str]]:
    """(id, name indented two spaces per level), depth-first."""
    out: list[tuple[int, str]] = []

    def walk(node: Node, depth: int) -> None:
        out.append((node.body_id, "  " * depth + node.name))
        for child in node.children:
            walk(child, depth + 1)

    for root in tree(world):
        walk(root, 0)
    return out


def belts_by_anchor(world: World) -> dict[int, list[Belt]]:
    """Belts listed under the body they hang from; a pair's belts go under its heavier body."""
    out: dict[int, list[Belt]] = {}
    for belt in world.belts:
        ids = [i for i in belt.parent_ids if i in {b.id for b in world.bodies}]
        if not ids:
            continue
        anchor = min(ids, key=lambda i: (-world.get(i).mass, i))
        out.setdefault(anchor, []).append(belt)
    return out
