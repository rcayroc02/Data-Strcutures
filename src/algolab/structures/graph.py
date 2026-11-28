"""Weighted directed or undirected graph stored as an adjacency list."""

import math
from collections.abc import Hashable, Iterator


class Graph[V: Hashable]:
    """Weighted graph stored as an adjacency list (dict of dicts).

    Directed or undirected, chosen at creation. Vertices only need to be
    hashable. Neighbors are returned in insertion order. Do not modify the
    graph while iterating over it.

    Implemented using Python's built-in ``dict`` (a hash table), which
    preserves insertion order for deterministic traversal. Replacing it with a
    custom hash table is an optional enhancement.

    Complexity (V vertices, E edges, d = degree of a vertex):
        add_vertex, add_edge, has_edge, weight, remove_edge, num_edges: O(1).
        neighbors, weighted_neighbors: O(d) to iterate.
        vertices: O(V). edges: O(V + E).
        remove_vertex: O(d) if undirected, O(V + E) if directed.
    """

    def __init__(self, directed: bool = False) -> None:
        """Create an empty graph.

        Args:
            directed: If True, edges go one way only. Defaults to undirected.

        Time: O(1).
        """
        self._directed = directed
        self._adj: dict[V, dict[V, float]] = {}
        self._edge_count = 0

    @property
    def directed(self) -> bool:
        """Return True if the graph is directed. Time: O(1)."""
        return self._directed

    def add_vertex(self, vertex: V) -> None:
        """Add vertex if it is missing. Time: O(1)."""
        if vertex not in self._adj:
            self._adj[vertex] = {}

    def add_edge(self, source: V, target: V, weight: float = 1) -> None:
        """Add an edge, or update its weight if it already exists. Time: O(1).

        Missing vertices are created.

        Raises:
            ValueError: If weight is NaN. Nothing is modified.
        """
        if math.isnan(weight):
            raise ValueError("edge weight cannot be NaN")
        self.add_vertex(source)
        self.add_vertex(target)
        if target not in self._adj[source]:
            self._edge_count += 1
        self._adj[source][target] = weight
        if not self._directed:
            self._adj[target][source] = weight

    def has_edge(self, source: V, target: V) -> bool:
        """Return True if edge (source, target) exists. Time: O(1).

        Returns False if either vertex is missing, without modifying the graph.
        """
        return source in self._adj and target in self._adj[source]

    def weight(self, source: V, target: V) -> float:
        """Return the weight of edge (source, target). Time: O(1).

        Raises:
            KeyError: If either vertex or the edge does not exist.
        """
        if source not in self._adj or target not in self._adj[source]:
            raise KeyError((source, target))
        return self._adj[source][target]

    def neighbors(self, vertex: V) -> Iterator[V]:
        """Return an iterator over vertex's neighbors in insertion order. Time: O(d) to iterate.

        Raises:
            KeyError: If vertex is not in the graph.
        """
        return iter(self._adj[vertex])

    def weighted_neighbors(self, vertex: V) -> Iterator[tuple[V, float]]:
        """Return an iterator of (neighbor, weight) pairs in insertion order. Time: O(d) to iterate.

        Raises:
            KeyError: If vertex is not in the graph.
        """
        return iter(self._adj[vertex].items())

    def vertices(self) -> Iterator[V]:
        """Return an iterator over all vertices in insertion order. Time: O(V) to iterate."""
        return iter(self._adj)

    def edges(self) -> Iterator[tuple[V, V, float]]:
        """Yield (source, target, weight) for every edge, once. Time: O(V + E)."""
        done: set[V] = set()
        for source, targets in self._adj.items():
            for target, weight in targets.items():
                if self._directed or target not in done:
                    yield (source, target, weight)
            done.add(source)

    def num_edges(self) -> int:
        """Return the number of edges (each undirected edge counts once). Time: O(1)."""
        return self._edge_count

    def remove_edge(self, source: V, target: V) -> None:
        """Remove edge (source, target). Time: O(1).

        Raises:
            KeyError: If either vertex or the edge does not exist.
        """
        if source not in self._adj or target not in self._adj[source]:
            raise KeyError((source, target))
        del self._adj[source][target]
        if not self._directed and source != target:
            del self._adj[target][source]
        self._edge_count -= 1

    def remove_vertex(self, vertex: V) -> None:
        """Remove vertex and all incident edges. Time: O(d) if undirected, O(V + E) if directed.

        Raises:
            KeyError: If vertex is not in the graph.
        """
        neighbors = self._adj.pop(vertex)
        self._edge_count -= len(neighbors)
        if not self._directed:
            for neighbor in neighbors:
                if neighbor != vertex:
                    del self._adj[neighbor][vertex]
        else:
            for other_neighbors in self._adj.values():
                if vertex in other_neighbors:
                    del other_neighbors[vertex]
                    self._edge_count -= 1

    def __len__(self) -> int:
        """Return the number of vertices in the graph. Time: O(1)."""
        return len(self._adj)

    def __contains__(self, vertex: object) -> bool:
        """Return True if vertex is in the graph. Time: O(1)."""
        return vertex in self._adj

    def __iter__(self) -> Iterator[V]:
        """Iterate over all vertices in insertion order. Time: O(V) to iterate."""
        return iter(self._adj)

    def __repr__(self) -> str:
        """Return a concise string representation of the graph. Time: O(1)."""
        return (
            f"Graph(directed={self._directed}, vertices={len(self._adj)}, edges={self._edge_count})"
        )
