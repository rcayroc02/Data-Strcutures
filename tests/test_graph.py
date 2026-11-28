import pytest
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule

from algolab.structures.graph import Graph


def test_empty_graph() -> None:
    graph: Graph[str] = Graph()

    assert len(graph) == 0
    assert not graph
    assert not graph.directed
    assert graph.num_edges() == 0
    assert list(graph.vertices()) == []
    assert list(graph.edges()) == []
    assert "A" not in graph
    assert repr(graph) == "Graph(directed=False, vertices=0, edges=0)"


def test_add_vertex_is_idempotent() -> None:
    graph: Graph[str] = Graph()
    graph.add_vertex("A")
    graph.add_vertex("A")

    assert len(graph) == 1
    assert list(graph.neighbors("A")) == []


def test_undirected_edges_are_symmetric_and_counted_once() -> None:
    graph: Graph[str] = Graph()
    graph.add_edge("A", "B", 2)

    assert graph.has_edge("A", "B") and graph.has_edge("B", "A")
    assert graph.weight("B", "A") == 2
    assert graph.num_edges() == 1
    assert list(graph.edges()) == [("A", "B", 2)]


def test_directed_edges_are_one_way() -> None:
    graph: Graph[str] = Graph(directed=True)
    graph.add_edge("A", "B")

    assert graph.directed
    assert graph.has_edge("A", "B") and not graph.has_edge("B", "A")
    assert list(graph.neighbors("B")) == []
    assert graph.weight("A", "B") == 1  # peso por defecto


def test_adding_an_existing_edge_updates_the_weight_without_duplicating() -> None:
    graph: Graph[str] = Graph()
    graph.add_edge("A", "B", 1)
    graph.add_edge("B", "A", 5)  # la misma arista no dirigida

    assert graph.num_edges() == 1
    assert graph.weight("A", "B") == 5


def test_self_loop_counts_once() -> None:
    graph: Graph[str] = Graph()
    graph.add_edge("A", "A", 3)

    assert graph.num_edges() == 1
    assert list(graph.edges()) == [("A", "A", 3)]
    assert list(graph.neighbors("A")) == ["A"]


def test_neighbors_come_out_in_insertion_order() -> None:
    graph: Graph[str] = Graph()
    for target in ("C", "A", "B"):
        graph.add_edge("X", target)

    assert list(graph.neighbors("X")) == ["C", "A", "B"]
    assert list(graph.vertices()) == ["X", "C", "A", "B"]
    assert list(graph) == ["X", "C", "A", "B"]


def test_weighted_neighbors_and_negative_or_zero_weights() -> None:
    graph: Graph[str] = Graph(directed=True)
    graph.add_edge("A", "B", 0)
    graph.add_edge("A", "C", -2.5)

    assert list(graph.weighted_neighbors("A")) == [("B", 0), ("C", -2.5)]
    assert repr(graph) == "Graph(directed=True, vertices=3, edges=2)"


def test_nan_weight_is_rejected_and_changes_nothing() -> None:
    graph: Graph[str] = Graph()

    with pytest.raises(ValueError):
        graph.add_edge("A", "B", float("nan"))

    assert len(graph) == 0


def test_lookups_on_missing_things() -> None:
    graph: Graph[str] = Graph()
    graph.add_edge("A", "B")

    assert not graph.has_edge("A", "Z")
    assert "Z" not in graph  # has_edge no creó el vértice
    with pytest.raises(KeyError):
        list(graph.neighbors("Z"))
    with pytest.raises(KeyError):
        list(graph.weighted_neighbors("Z"))
    with pytest.raises(KeyError):
        graph.weight("A", "Z")
    with pytest.raises(KeyError):
        graph.remove_edge("A", "Z")
    with pytest.raises(KeyError):
        graph.remove_vertex("Z")


def test_remove_edge_keeps_the_vertices() -> None:
    graph: Graph[str] = Graph()
    graph.add_edge("A", "B")

    graph.remove_edge("B", "A")

    assert not graph.has_edge("A", "B")
    assert graph.num_edges() == 0
    assert len(graph) == 2


def test_remove_self_loop_undirected_and_directed() -> None:
    for directed in (False, True):
        graph: Graph[str] = Graph(directed=directed)
        graph.add_edge("A", "A", 4)
        graph.remove_edge("A", "A")

        assert not graph.has_edge("A", "A")
        assert graph.num_edges() == 0
        assert "A" in graph


def test_remove_vertex_removes_incoming_and_outgoing_edges() -> None:
    graph: Graph[str] = Graph(directed=True)
    for u, v in [("A", "B"), ("B", "C"), ("C", "B"), ("B", "B")]:
        graph.add_edge(u, v)

    graph.remove_vertex("B")

    assert list(graph.vertices()) == ["A", "C"]
    assert graph.num_edges() == 0
    assert list(graph.neighbors("A")) == []


def test_remove_vertex_undirected_with_self_loop() -> None:
    graph: Graph[str] = Graph(directed=False)
    for u, v in [("A", "B"), ("B", "C"), ("B", "B")]:
        graph.add_edge(u, v)

    graph.remove_vertex("B")

    assert list(graph.vertices()) == ["A", "C"]
    assert graph.num_edges() == 0
    assert list(graph.neighbors("A")) == []
    assert list(graph.neighbors("C")) == []


def test_non_comparable_hashable_vertices() -> None:
    class Node:
        pass

    n1, n2 = Node(), Node()
    graph: Graph[Node] = Graph()
    graph.add_edge(n1, n2, 1.5)

    assert graph.has_edge(n1, n2)
    assert graph.weight(n2, n1) == 1.5


class GraphMachine(RuleBasedStateMachine):
    directed = False

    def __init__(self) -> None:
        super().__init__()
        self.real: Graph[int] = Graph(directed=self.directed)
        self.vertices: set[int] = set()
        self.arcs: dict[tuple[int, int], int] = {}

    @rule(v=st.integers(0, 4))
    def add_vertex(self, v: int) -> None:
        self.real.add_vertex(v)
        self.vertices.add(v)

    @rule(u=st.integers(0, 4), v=st.integers(0, 4), w=st.integers(0, 9))
    def add_edge(self, u: int, v: int, w: int) -> None:
        self.real.add_edge(u, v, w)
        self.vertices |= {u, v}
        self.arcs[(u, v)] = w
        if not self.directed:
            self.arcs[(v, u)] = w

    @rule(u=st.integers(0, 4), v=st.integers(0, 4))
    def remove_edge(self, u: int, v: int) -> None:
        if (u, v) in self.arcs:
            self.real.remove_edge(u, v)
            del self.arcs[(u, v)]
            if not self.directed:
                self.arcs.pop((v, u), None)
        else:
            with pytest.raises(KeyError):
                self.real.remove_edge(u, v)

    @rule(v=st.integers(0, 4))
    def remove_vertex(self, v: int) -> None:
        if v in self.vertices:
            self.real.remove_vertex(v)
            self.vertices.remove(v)
            self.arcs = {k: w for k, w in self.arcs.items() if v not in k}
        else:
            with pytest.raises(KeyError):
                self.real.remove_vertex(v)

    @invariant()
    def matches_the_model(self) -> None:
        assert set(self.real.vertices()) == self.vertices
        assert set(self.real) == self.vertices
        assert len(self.real) == len(self.vertices)
        for u in self.vertices:
            expected = {b: w for (a, b), w in self.arcs.items() if a == u}
            assert dict(self.real.weighted_neighbors(u)) == expected
        unordered = {frozenset(arc) for arc in self.arcs}
        expected_edges = len(self.arcs) if self.directed else len(unordered)
        assert self.real.num_edges() == expected_edges
        assert len(list(self.real.edges())) == expected_edges


class DirectedGraphMachine(GraphMachine):
    directed = True


TestUndirectedGraph = GraphMachine.TestCase
TestDirectedGraph = DirectedGraphMachine.TestCase
