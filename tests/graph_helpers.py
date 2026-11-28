import math

from hypothesis import strategies as st

from algolab.structures.graph import Graph


@st.composite
def random_graphs(draw):
    """Describe a small random graph: (n, directed, edges, source)."""
    n = draw(st.integers(1, 8))
    directed = draw(st.booleans())
    vertex = st.integers(0, n - 1)
    edges = draw(st.lists(st.tuples(vertex, vertex, st.integers(0, 10)), max_size=20))
    source = draw(vertex)
    return n, directed, edges, source


def build(n, directed, edges):
    """Build the Graph and the dict of directed arcs it should contain."""
    graph = Graph[int](directed=directed)
    for v in range(n):
        graph.add_vertex(v)
    arcs: dict[tuple[int, int], int] = {}
    for u, v, w in edges:
        graph.add_edge(u, v, w)
        arcs[(u, v)] = w  # si se repite, gana la última, igual que en Graph
        if not directed:
            arcs[(v, u)] = w
    return graph, arcs


def bellman_ford(n, arcs, source, unit=False):
    """Reference shortest distances. With unit=True every arc weighs 1."""
    dist = {v: math.inf for v in range(n)}
    dist[source] = 0
    for _ in range(n - 1):
        changed = False
        for (u, v), w in arcs.items():
            step = 1 if unit else w
            if dist[u] + step < dist[v]:
                dist[v] = dist[u] + step
                changed = True
        if not changed:
            break
    return {v: d for v, d in dist.items() if d != math.inf}
