"""Pure helpers that turn user input and library objects into renderable data.

Nothing here depends on a UI framework: the functions parse and validate text
typed by a user, summarize traced steps, and build Graphviz DOT source. That
keeps the visualizer thin and lets these pieces be unit tested and type checked
like the rest of the library.
"""

import math
from collections import Counter
from collections.abc import Hashable, Mapping, Sequence
from typing import Any, Protocol

from algolab.structures.bst import BinarySearchTree
from algolab.structures.graph import Graph
from algolab.tracing import Step


class OrderedKey(Protocol):
    """A value that can be ordered with ``<`` and used as a dict key."""

    def __lt__(self, other: Any, /) -> bool: ...  # noqa: D105
    def __hash__(self) -> int: ...  # noqa: D105


# ----------------------------------------------------------------------
# Input parsing
# ----------------------------------------------------------------------


def parse_numbers(text: str, max_items: int = 50) -> list[int]:
    """Parse a comma-separated list of integers typed by a user.

    Blank entries (for example, a trailing comma) are ignored.

    Args:
        text: Input such as ``"5, 3, 8"``.
        max_items: Largest number of values accepted.

    Returns:
        The integers in the order they were typed.

    Raises:
        ValueError: With a message suitable for showing to the user, if an
            entry is not an integer, no numbers were given, or there are more
            than max_items.

    Time: O(n) in the length of text.
    """
    values: list[int] = []
    for part in text.split(","):
        entry = part.strip()
        if not entry:
            continue
        try:
            values.append(int(entry))
        except ValueError:
            raise ValueError(f"'{entry}' is not an integer") from None
    if not values:
        raise ValueError("Enter at least one number")
    if len(values) > max_items:
        raise ValueError(f"Enter at most {max_items} numbers (got {len(values)})")
    return values


def parse_edges(text: str, max_edges: int = 60) -> list[tuple[str, str, float]]:
    """Parse one edge per line, written as ``source target [weight]``.

    The weight defaults to 1. Blank lines and lines starting with ``#`` are
    ignored. Vertex names are any text without spaces.

    Args:
        text: Multi-line edge list, for example the two lines ``A B 4`` and ``B C``.
        max_edges: Largest number of edges accepted.

    Returns:
        A list of ``(source, target, weight)`` tuples in input order.

    Raises:
        ValueError: With a message naming the offending line, if a line does
            not have 2 or 3 fields, the weight is not a finite number, no
            edges were given, or there are more than max_edges.

    Time: O(n) in the length of text.
    """
    edges: list[tuple[str, str, float]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        fields = line.split()
        if not fields or fields[0].startswith("#"):
            continue
        if len(fields) not in (2, 3):
            raise ValueError(
                f"Line {line_number}: expected 'source target [weight]', got '{line.strip()}'"
            )
        weight = 1.0
        if len(fields) == 3:
            try:
                weight = float(fields[2])
            except ValueError:
                raise ValueError(
                    f"Line {line_number}: weight '{fields[2]}' is not a number"
                ) from None
            if not math.isfinite(weight):
                raise ValueError(f"Line {line_number}: weight must be a finite number")
        edges.append((fields[0], fields[1], weight))
    if not edges:
        raise ValueError("Enter at least one edge")
    if len(edges) > max_edges:
        raise ValueError(f"Enter at most {max_edges} edges (got {len(edges)})")
    return edges


# ----------------------------------------------------------------------
# Step summaries
# ----------------------------------------------------------------------


def count_actions(steps: Sequence[Step], upto: int) -> Counter[str]:
    """Count each action in ``steps[0..upto]``, both ends inclusive.

    Args:
        steps: Steps produced by one of the ``*_steps`` generators.
        upto: Index of the current step. Values past the end count every step.

    Returns:
        A Counter mapping action names (for example ``"compare"``) to counts.
        Missing actions count as 0.

    Time: O(upto).
    """
    return Counter(step.action for step in steps[: upto + 1])


# ----------------------------------------------------------------------
# Graphviz DOT output
# ----------------------------------------------------------------------


def _escape(text: str) -> str:
    """Escape backslashes and double quotes for use inside a DOT string."""
    return text.replace("\\", "\\\\").replace('"', '\\"')


def _quote(text: str) -> str:
    """Return text as a quoted DOT identifier."""
    return f'"{_escape(text)}"'


def _format_weight(weight: float) -> str:
    """Show integral weights without a decimal point."""
    return str(int(weight)) if weight.is_integer() else f"{weight:g}"


def graph_to_dot[V: Hashable](
    graph: Graph[V],
    node_colors: Mapping[V, str] | None = None,
    node_labels: Mapping[V, str] | None = None,
    highlight_edges: frozenset[tuple[V, V]] = frozenset(),
) -> str:
    """Return Graphviz DOT source that draws graph.

    Args:
        graph: The graph to draw. Edge weights are shown as labels.
        node_colors: Fill color per vertex (any Graphviz color). Vertices
            not listed are white.
        node_labels: Extra text shown under the vertex name, for example a
            distance. Vertices not listed show only their name.
        highlight_edges: Edges to draw thick and red, as (source, target)
            pairs. For an undirected graph either orientation matches.

    Time: O(V + E).
    """
    colors = node_colors or {}
    labels = node_labels or {}
    keyword, arrow = ("digraph", "->") if graph.directed else ("graph", "--")
    lines = [
        f"{keyword} G {{",
        "  rankdir=LR;",
        '  node [shape=circle, style=filled, fontname="Helvetica", fillcolor=white];',
        '  edge [fontname="Helvetica"];',
    ]
    for vertex in graph.vertices():
        label = _escape(str(vertex))
        if vertex in labels:
            label = f"{label}\\n{_escape(labels[vertex])}"  # DOT's own line break escape
        color = colors.get(vertex, "white")
        lines.append(f'  {_quote(str(vertex))} [label="{label}", fillcolor={_quote(color)}];')
    for source, target, weight in graph.edges():
        attributes = [f"label={_quote(_format_weight(weight))}"]
        highlighted = (source, target) in highlight_edges or (
            not graph.directed and (target, source) in highlight_edges
        )
        if highlighted:
            attributes.append('color="red", penwidth=3')
        lines.append(
            f"  {_quote(str(source))} {arrow} {_quote(str(target))} [{', '.join(attributes)}];"
        )
    lines.append("}")
    return "\n".join(lines)


def bst_to_dot[T: OrderedKey](
    tree: BinarySearchTree[T],
    node_colors: Mapping[T, str] | None = None,
) -> str:
    """Return Graphviz DOT source that draws tree with left and right kept apart.

    Graphviz would draw a lone child straight below its parent, hiding whether
    it is a left or right child, so an invisible placeholder fills the missing
    side of any node that has exactly one child.

    Args:
        tree: The tree to draw.
        node_colors: Fill color per value. Values not listed are white.

    Time: O(n).
    """
    colors = node_colors or {}
    ids = {value: f"n{i}" for i, value in enumerate(tree.level_order())}
    children: dict[T, list[T | None]] = {value: [None, None] for value in ids}
    for parent, child in tree.edges():
        children[parent][0 if child < parent else 1] = child

    lines = [
        "digraph BST {",
        "  ordering=out;",
        '  node [shape=circle, style=filled, fontname="Helvetica", fillcolor=white];',
    ]
    for value, node_id in ids.items():
        color = colors.get(value, "white")
        lines.append(f"  {node_id} [label={_quote(str(value))}, fillcolor={_quote(color)}];")
    for value, node_id in ids.items():
        left, right = children[value]
        if left is None and right is None:
            continue
        for side, side_child in (("L", left), ("R", right)):
            if side_child is None:
                lines.append(f'  {node_id}{side} [label="", style=invis, width=0.3];')
                lines.append(f"  {node_id} -> {node_id}{side} [style=invis];")
            else:
                lines.append(f"  {node_id} -> {ids[side_child]};")
    lines.append("}")
    return "\n".join(lines)
