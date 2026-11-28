import math
from itertools import pairwise

import pytest
from graph_helpers import bellman_ford, build, random_graphs
from hypothesis import given

from algolab.algorithms.shortest_path import (
    dijkstra,
    dijkstra_steps,
    reconstruct_path,
)
from algolab.structures.graph import Graph

type GraphCase = tuple[int, bool, list[tuple[int, int, int]], int]


def weighted() -> Graph[str]:
    graph: Graph[str] = Graph(directed=True)
    edges = [
        ("A", "B", 4),
        ("A", "C", 1),
        ("C", "B", 2),
        ("B", "D", 1),
        ("C", "D", 5),
        ("D", "E", 3),
    ]
    for u, v, w in edges:
        graph.add_edge(u, v, w)
    graph.add_vertex("F")
    return graph


def test_known_distances_and_paths() -> None:
    distances, previous = dijkstra(weighted(), "A")

    assert distances == {"A": 0, "C": 1, "B": 3, "D": 4, "E": 7}
    assert "A" not in previous
    assert "F" not in previous
    assert reconstruct_path(previous, "A", "E") == ["A", "C", "B", "D", "E"]
    assert reconstruct_path(previous, "A", "A") == ["A"]
    assert reconstruct_path(previous, "A", "F") is None


def test_negative_weight_anywhere_is_rejected() -> None:
    graph: Graph[str] = Graph(directed=True)
    graph.add_edge("A", "B", 2)
    graph.add_edge("X", "Y", -1)  # inalcanzable desde A

    with pytest.raises(ValueError):
        dijkstra(graph, "A")

    steps_gen = dijkstra_steps(graph, "A")
    with pytest.raises(ValueError):
        list(steps_gen)


def test_missing_source_raises_key_error() -> None:
    graph = weighted()

    with pytest.raises(KeyError):
        dijkstra(graph, "Z")

    steps_gen = dijkstra_steps(graph, "Z")
    with pytest.raises(KeyError):
        list(steps_gen)


def test_zero_weight_cycle_terminates() -> None:
    graph: Graph[int] = Graph(directed=True)
    for u, v in [(1, 2), (2, 1), (2, 3)]:
        graph.add_edge(u, v, 0)

    distances, previous = dijkstra(graph, 1)

    assert distances == {1: 0, 2: 0, 3: 0}
    assert reconstruct_path(previous, 1, 3) == [1, 2, 3]


def test_non_comparable_vertices_with_tied_paths() -> None:
    start, mid_a, mid_b, goal = object(), object(), object(), object()
    graph: Graph[object] = Graph(directed=True)
    graph.add_edge(start, mid_a, 1)
    graph.add_edge(start, mid_b, 1)
    graph.add_edge(mid_a, goal, 1)
    graph.add_edge(mid_b, goal, 1)

    distances, previous = dijkstra(graph, start)

    assert distances[goal] == 2
    path = reconstruct_path(previous, start, goal)
    assert path in ([start, mid_a, goal], [start, mid_b, goal])


def test_dijkstra_does_not_modify_the_graph() -> None:
    graph = weighted()
    before_edges = list(graph.edges())
    before_vertices = list(graph.vertices())

    dijkstra(graph, "A")
    assert list(graph.edges()) == before_edges
    assert list(graph.vertices()) == before_vertices

    list(dijkstra_steps(graph, "A"))
    assert list(graph.edges()) == before_edges
    assert list(graph.vertices()) == before_vertices


def test_deep_chain_computes_exact_distance() -> None:
    depth = 2000
    graph: Graph[int] = Graph(directed=True)
    for i in range(depth - 1):
        graph.add_edge(i, i + 1, 2)

    distances, previous = dijkstra(graph, 0)

    assert distances[depth - 1] == 2 * (depth - 1)
    assert reconstruct_path(previous, 0, depth - 1) == list(range(depth))


def test_dijkstra_steps_skips_stale_entries_and_highlights_relax_pair() -> None:
    steps = list(dijkstra_steps(weighted(), "A"))

    assert any(step.action == "skip" for step in steps)
    relax_steps = [step for step in steps if step.action == "relax"]
    assert relax_steps
    assert all(len(step.highlights) == 2 for step in relax_steps)


@given(random_graphs())
def test_dijkstra_matches_bellman_ford(case: GraphCase) -> None:
    n, directed, edges, source = case
    graph, arcs = build(n, directed, edges)

    distances, _ = dijkstra(graph, source)

    assert distances == bellman_ford(n, arcs, source)


@given(random_graphs())
def test_reconstructed_paths_are_valid_and_have_the_reported_length(
    case: GraphCase,
) -> None:
    n, directed, edges, source = case
    graph, arcs = build(n, directed, edges)
    distances, previous = dijkstra(graph, source)

    for target, distance in distances.items():
        path = reconstruct_path(previous, source, target)
        assert path is not None
        assert path[0] == source and path[-1] == target
        assert sum(arcs[(a, b)] for a, b in pairwise(path)) == distance

    for target in set(range(n)) - set(distances):
        assert reconstruct_path(previous, source, target) is None


@given(random_graphs())
def test_dijkstra_steps_agree_with_the_plain_version(case: GraphCase) -> None:
    n, directed, edges, source = case
    graph, _ = build(n, directed, edges)
    order = list(graph.vertices())
    distances, _ = dijkstra(graph, source)
    steps = list(dijkstra_steps(graph, source))

    # Misma respuesta final.
    assert steps[-1].action == "done"
    assert steps[-1].highlights == ()
    assert steps[-1].state == tuple(distances.get(v, math.inf) for v in order)

    # Una distancia nunca aumenta de un paso al siguiente.
    for before, after in pairwise(steps):
        assert all(new <= old for old, new in zip(before.state, after.state, strict=True))

    # Los vértices se fijan en orden de distancia no decreciente, una sola vez cada uno.
    visited_indices = [s.highlights[0] for s in steps if s.action == "visit"]
    visited = [s.state[s.highlights[0]] for s in steps if s.action == "visit"]
    assert visited == sorted(visited)
    assert len(visited_indices) == len(set(visited_indices)) == len(distances)
