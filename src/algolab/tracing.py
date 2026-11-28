"""The Step record that every `*_steps` generator yields for the visualizer."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Step:
    """One observable moment of an algorithm, consumed by the visualizer."""

    action: str  # "compare", "swap", "write", "found", "not_found", "done"
    state: tuple[Any, ...]  # snapshot of the data at this moment
    highlights: tuple[int, ...] = ()  # indices to emphasize
    description: str = ""
