"""Single-source shortest paths (Dijkstra), path reconstruction and tracing."""

import math
from collections.abc import Hashable, Iterator

from algolab.structures.graph import Graph
from algolab.structures.heap import PriorityQueue
from algolab.tracing import Step


def _validate_dijkstra_inputs[V: Hashable](graph: Graph[V], source: V) -> None:
    """Validate that source exists and the graph has no negative edge weights."""
    if source not in graph:
        raise KeyError(source)
    for _, _, weight in graph.edges():
        if weight < 0:
            raise ValueError("Dijkstra's algorithm does not support negative edge weights")


def dijkstra[V: Hashable](
    graph: Graph[V],
    source: V,
) -> tuple[dict[V, float], dict[V, V]]:
    """Compute shortest-path distances and predecessors from source.

    Uses lazy deletion on a PriorityQueue with tie-breaking counter.
    Unreachable vertices are omitted from both returned dictionaries, and
    source is omitted from previous.

    Complexity:
        Time: O((V + E) log V).
        Space: O(V + E).

    Raises:
        KeyError: If source is not in the graph.
        ValueError: If any edge in the graph has a negative weight.
    """
    _validate_dijkstra_inputs(graph, source)

    distances: dict[V, float] = {source: 0}
    previous: dict[V, V] = {}
    pq: PriorityQueue[float, V] = PriorityQueue()
    pq.push(0, source)

    while not pq.is_empty():
        dist, vertex = pq.pop()
        if distances[vertex] < dist:
            continue
        for neighbor, weight in graph.weighted_neighbors(vertex):
            candidate = dist + weight
            if neighbor not in distances or candidate < distances[neighbor]:
                distances[neighbor] = candidate
                previous[neighbor] = vertex
                pq.push(candidate, neighbor)

    return distances, previous


def reconstruct_path[V: Hashable](
    previous: dict[V, V],
    source: V,
    target: V,
) -> list[V] | None:
    """Reconstruct the shortest path from source to target using previous.

    Returns [source] if target == source, or None if target is unreachable.

    Complexity:
        Time: O(V).
        Space: O(V).
    """
    if target == source:
        return [source]
    if target not in previous:
        return None

    path: list[V] = [target]
    current = target
    while current != source:
        if current not in previous:
            return None
        current = previous[current]
        path.append(current)
    path.reverse()
    return path


def dijkstra_steps[V: Hashable](
    graph: Graph[V],
    source: V,
) -> Iterator[Step]:
    """Yield visualization steps for Dijkstra's algorithm from source.

    Each Step has state aligned with tuple(graph.vertices()), containing the
    current best distance for each vertex (math.inf if not yet reached).
    Validation is lazy: errors are raised when iteration begins. Do not modify
    the graph while consuming steps.

    Complexity:
        Time: O((V + E) log V + V * steps), because each step copies O(V) state.
        Space: O(V + E).

    Raises:
        KeyError: If source is not in the graph (raised on first iteration).
        ValueError: If any edge in the graph has a negative weight (raised on first iteration).
    """
    _validate_dijkstra_inputs(graph, source)

    vertices = tuple(graph.vertices())
    index = {vertex: i for i, vertex in enumerate(vertices)}
    state: list[float] = [math.inf] * len(vertices)
    state[index[source]] = 0

    distances: dict[V, float] = {source: 0}
    pq: PriorityQueue[float, V] = PriorityQueue()
    pq.push(0, source)

    while not pq.is_empty():
        dist, vertex = pq.pop()
        vertex_idx = index[vertex]
        if distances[vertex] < dist:
            yield Step(
                state=tuple(state),
                highlights=(vertex_idx,),
                action="skip",
            )
            continue

        yield Step(
            state=tuple(state),
            highlights=(vertex_idx,),
            action="visit",
        )

        for neighbor, weight in graph.weighted_neighbors(vertex):
            candidate = dist + weight
            if neighbor not in distances or candidate < distances[neighbor]:
                distances[neighbor] = candidate
                neighbor_idx = index[neighbor]
                state[neighbor_idx] = candidate
                pq.push(candidate, neighbor)
                yield Step(
                    state=tuple(state),
                    highlights=(vertex_idx, neighbor_idx),
                    action="relax",
                )

    yield Step(state=tuple(state), highlights=(), action="done")
