from collections.abc import Hashable
from itertools import pairwise

import pytest
from graph_helpers import bellman_ford, build, random_graphs
from hypothesis import given

from algolab.algorithms.traversal import (
    bfs,
    bfs_shortest_path,
    bfs_steps,
    dfs,
    dfs_steps,
)
from algolab.structures.graph import Graph

type GraphCase = tuple[int, bool, list[tuple[int, int, int]], int]


def sample() -> Graph[str]:
    graph: Graph[str] = Graph()
    for u, v in [("A", "B"), ("A", "C"), ("B", "D"), ("C", "D"), ("D", "E")]:
        graph.add_edge(u, v)
    graph.add_vertex("F")  # aislado
    return graph


def test_bfs_and_dfs_on_sample_graph() -> None:
    graph = sample()

    assert list(bfs(graph, "A")) == ["A", "B", "C", "D", "E"]
    assert list(dfs(graph, "A")) == ["A", "B", "D", "C", "E"]


def test_isolated_vertex() -> None:
    graph = sample()

    assert list(bfs(graph, "F")) == ["F"]
    assert list(dfs(graph, "F")) == ["F"]


def test_bfs_shortest_path_on_sample_graph() -> None:
    graph = sample()

    assert bfs_shortest_path(graph, "A", "E") == ["A", "B", "D", "E"]
    assert bfs_shortest_path(graph, "A", "A") == ["A"]
    assert bfs_shortest_path(graph, "A", "F") is None


def test_missing_vertices_raise_key_error() -> None:
    graph = sample()

    # Validación perezosa en generadores: no falla al crear, sino al consumir
    bfs_gen = bfs(graph, "Z")
    dfs_gen = dfs(graph, "Z")
    bfs_steps_gen = bfs_steps(graph, "Z")
    dfs_steps_gen = dfs_steps(graph, "Z")

    with pytest.raises(KeyError):
        list(bfs_gen)
    with pytest.raises(KeyError):
        list(dfs_gen)
    with pytest.raises(KeyError):
        list(bfs_steps_gen)
    with pytest.raises(KeyError):
        list(dfs_steps_gen)

    with pytest.raises(KeyError):
        bfs_shortest_path(graph, "Z", "A")
    with pytest.raises(KeyError):
        bfs_shortest_path(graph, "A", "Z")


def test_directed_graph_follows_edge_direction() -> None:
    graph: Graph[int] = Graph(directed=True)
    graph.add_edge(1, 2)
    graph.add_edge(3, 2)

    assert list(bfs(graph, 1)) == [1, 2]
    assert list(bfs(graph, 2)) == [2]
    assert list(dfs(graph, 1)) == [1, 2]
    assert list(dfs(graph, 2)) == [2]
    assert bfs_shortest_path(graph, 1, 2) == [1, 2]
    assert bfs_shortest_path(graph, 2, 1) is None


def test_cycle_terminates_without_repeats() -> None:
    graph: Graph[str] = Graph()
    for u, v in [("A", "B"), ("B", "C"), ("C", "A")]:
        graph.add_edge(u, v)

    bfs_order = list(bfs(graph, "A"))
    dfs_order = list(dfs(graph, "A"))

    assert bfs_order == ["A", "B", "C"]
    assert dfs_order == ["A", "B", "C"]
    assert len(bfs_order) == len(set(bfs_order))
    assert len(dfs_order) == len(set(dfs_order))


def test_deep_chain_does_not_hit_recursion_limit() -> None:
    depth = 2000
    graph: Graph[int] = Graph(directed=True)
    for i in range(depth - 1):
        graph.add_edge(i, i + 1)

    expected = list(range(depth))

    assert list(bfs(graph, 0)) == expected
    assert list(dfs(graph, 0)) == expected
    assert bfs_shortest_path(graph, 0, depth - 1) == expected


def recursive_dfs[V: Hashable](graph: Graph[V], start: V) -> list[V]:
    order: list[V] = []
    seen: set[V] = set()

    def visit(vertex: V) -> None:
        seen.add(vertex)
        order.append(vertex)
        for neighbor in graph.neighbors(vertex):
            if neighbor not in seen:
                visit(neighbor)

    visit(start)
    return order


@given(random_graphs())
def test_bfs_and_dfs_reach_exactly_the_reachable_vertices(case: GraphCase) -> None:
    n, directed, edges, source = case
    graph, arcs = build(n, directed, edges)
    reachable = set(bellman_ford(n, arcs, source))

    bfs_order = list(bfs(graph, source))
    dfs_order = list(dfs(graph, source))

    assert set(bfs_order) == set(dfs_order) == reachable
    assert len(bfs_order) == len(set(bfs_order))
    assert len(dfs_order) == len(set(dfs_order))


@given(random_graphs())
def test_bfs_paths_use_the_minimum_number_of_edges(case: GraphCase) -> None:
    n, directed, edges, source = case
    graph, arcs = build(n, directed, edges)
    hops = bellman_ford(n, arcs, source, unit=True)

    for target in range(n):
        path = bfs_shortest_path(graph, source, target)
        if target in hops:
            assert path is not None
            assert path[0] == source and path[-1] == target
            assert len(path) - 1 == hops[target]
            assert all(graph.has_edge(a, b) for a, b in pairwise(path))
        else:
            assert path is None


@given(random_graphs())
def test_iterative_dfs_matches_the_recursive_order(case: GraphCase) -> None:
    n, directed, edges, source = case
    graph, _ = build(n, directed, edges)

    assert list(dfs(graph, source)) == recursive_dfs(graph, source)


@given(random_graphs())
def test_bfs_steps_contract(case: GraphCase) -> None:
    n, directed, edges, source = case
    graph, _ = build(n, directed, edges)
    order = list(graph.vertices())
    expected_visit = list(bfs(graph, source))
    reachable = set(expected_visit)

    steps = list(bfs_steps(graph, source))

    assert steps
    assert all(len(step.state) == len(order) for step in steps)
    visit_order = [order[step.highlights[0]] for step in steps if step.action == "visit"]
    assert visit_order == expected_visit

    last = steps[-1]
    assert last.action == "done"
    assert last.highlights == ()
    expected_final_state = tuple("visited" if vertex in reachable else "unseen" for vertex in order)
    assert last.state == expected_final_state


@given(random_graphs())
def test_dfs_steps_contract(case: GraphCase) -> None:
    n, directed, edges, source = case
    graph, _ = build(n, directed, edges)
    order = list(graph.vertices())
    expected_visit = list(dfs(graph, source))
    reachable = set(expected_visit)

    steps = list(dfs_steps(graph, source))

    assert steps
    assert all(len(step.state) == len(order) for step in steps)
    visit_order = [order[step.highlights[0]] for step in steps if step.action == "visit"]
    backtrack_count = sum(1 for step in steps if step.action == "backtrack")

    assert visit_order == expected_visit
    assert backtrack_count == len(visit_order)

    last = steps[-1]
    assert last.action == "done"
    assert last.highlights == ()
    expected_final_state = tuple(
        "finished" if vertex in reachable else "unseen" for vertex in order
    )
    assert last.state == expected_final_state
