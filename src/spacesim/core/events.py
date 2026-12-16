"""General simulation events: anything with a time and a display text."""

from dataclasses import dataclass
from typing import Protocol


class Event(Protocol):
    time: float

    @property
    def text(self) -> str: ...


@dataclass(frozen=True)
class Notice:
    time: float
    text: str
