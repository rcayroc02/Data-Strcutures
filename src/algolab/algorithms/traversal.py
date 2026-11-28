"""Graph traversals (BFS, DFS), unweighted shortest paths and tracing."""

from collections.abc import Hashable, Iterator

from algolab.structures.graph import Graph
from algolab.structures.stack_queue import Queue, Stack
from algolab.tracing import Step


def bfs[V: Hashable](graph: Graph[V], start: V) -> Iterator[V]:
    """Yield the vertices reachable from start, level by level.

    Validation is lazy: KeyError is raised when iteration begins, not when
    the generator is created. Do not modify the graph while iterating.

    Complexity:
        Time: O(V + E).
        Space: O(V).

    Raises:
        KeyError: If start is not in the graph (raised on first iteration).
    """
    if start not in graph:
        raise KeyError(start)

    seen: set[V] = {start}
    queue: Queue[V] = Queue()
    queue.enqueue(start)

    while not queue.is_empty():
        vertex = queue.dequeue()
        yield vertex
        for neighbor in graph.neighbors(vertex):
            if neighbor not in seen:
                seen.add(neighbor)
                queue.enqueue(neighbor)


def bfs_shortest_path[V: Hashable](
    graph: Graph[V],
    start: V,
    goal: V,
) -> list[V] | None:
    """Return a shortest path (fewest edges) from start to goal, or None.

    Returns [start] when start == goal.

    Complexity:
        Time: O(V + E).
        Space: O(V).

    Raises:
        KeyError: If start or goal is not in the graph.
    """
    if start not in graph:
        raise KeyError(start)
    if goal not in graph:
        raise KeyError(goal)
    if start == goal:
        return [start]

    seen: set[V] = {start}
    parent: dict[V, V] = {}
    queue: Queue[V] = Queue()
    queue.enqueue(start)

    while not queue.is_empty():
        vertex = queue.dequeue()
        for neighbor in graph.neighbors(vertex):
            if neighbor not in seen:
                seen.add(neighbor)
                parent[neighbor] = vertex
                if neighbor == goal:
                    path: list[V] = [goal]
                    current = goal
                    while current != start:
                        current = parent[current]
                        path.append(current)
                    path.reverse()
                    return path
                queue.enqueue(neighbor)

    return None


def dfs[V: Hashable](graph: Graph[V], start: V) -> Iterator[V]:
    """Yield the vertices reachable from start in recursive-equivalent preorder.

    Uses an explicit stack of neighbor iterators to remain iterative while
    preserving the exact visitation order of a recursive DFS. Validation is
    lazy: KeyError is raised when iteration begins, not when the generator is
    created. Do not modify the graph while iterating.

    Complexity:
        Time: O(V + E).
        Space: O(V).

    Raises:
        KeyError: If start is not in the graph (raised on first iteration).
    """
    if start not in graph:
        raise KeyError(start)

    seen: set[V] = {start}
    yield start
    stack: Stack[Iterator[V]] = Stack()
    stack.push(iter(graph.neighbors(start)))

    while not stack.is_empty():
        neighbors = stack.peek()
        for neighbor in neighbors:
            if neighbor not in seen:
                seen.add(neighbor)
                yield neighbor
                stack.push(iter(graph.neighbors(neighbor)))
                break
        else:
            stack.pop()


def bfs_steps[V: Hashable](graph: Graph[V], start: V) -> Iterator[Step]:
    """Yield visualization steps for breadth-first search from start.

    Each Step has state aligned with tuple(graph.vertices()), with values
    "unseen", "queued", or "visited". Validation is lazy: KeyError is raised
    when iteration begins. Do not modify the graph while consuming steps.

    Complexity:
        Time: O(V * (V + E)), because each step copies O(V) state.
        Space: O(V).

    Raises:
        KeyError: If start is not in the graph (raised on first iteration).
    """
    if start not in graph:
        raise KeyError(start)

    vertices = tuple(graph.vertices())
    index = {vertex: i for i, vertex in enumerate(vertices)}
    state: list[str] = ["unseen"] * len(vertices)

    seen: set[V] = {start}
    queue: Queue[V] = Queue()
    queue.enqueue(start)
    start_idx = index[start]
    state[start_idx] = "queued"
    yield Step(state=tuple(state), highlights=(start_idx,), action="discover")

    while not queue.is_empty():
        vertex = queue.dequeue()
        vertex_idx = index[vertex]
        state[vertex_idx] = "visited"
        yield Step(state=tuple(state), highlights=(vertex_idx,), action="visit")

        for neighbor in graph.neighbors(vertex):
            if neighbor not in seen:
                seen.add(neighbor)
                queue.enqueue(neighbor)
                neighbor_idx = index[neighbor]
                state[neighbor_idx] = "queued"
                yield Step(
                    state=tuple(state),
                    highlights=(neighbor_idx,),
                    action="discover",
                )

    yield Step(state=tuple(state), highlights=(), action="done")


def dfs_steps[V: Hashable](graph: Graph[V], start: V) -> Iterator[Step]:
    """Yield visualization steps for iterative preorder depth-first search.

    Each Step has state aligned with tuple(graph.vertices()), with values
    "unseen", "active", or "finished". Validation is lazy: KeyError is raised
    when iteration begins. Do not modify the graph while consuming steps.

    Complexity:
        Time: O(V * (V + E)), because each step copies O(V) state.
        Space: O(V).

    Raises:
        KeyError: If start is not in the graph (raised on first iteration).
    """
    if start not in graph:
        raise KeyError(start)

    vertices = tuple(graph.vertices())
    index = {vertex: i for i, vertex in enumerate(vertices)}
    state: list[str] = ["unseen"] * len(vertices)

    seen: set[V] = {start}
    start_idx = index[start]
    state[start_idx] = "active"
    yield Step(state=tuple(state), highlights=(start_idx,), action="visit")

    stack: Stack[tuple[V, Iterator[V]]] = Stack()
    stack.push((start, iter(graph.neighbors(start))))

    while not stack.is_empty():
        vertex, neighbors = stack.peek()
        for neighbor in neighbors:
            if neighbor not in seen:
                seen.add(neighbor)
                neighbor_idx = index[neighbor]
                state[neighbor_idx] = "active"
                yield Step(
                    state=tuple(state),
                    highlights=(neighbor_idx,),
                    action="visit",
                )
                stack.push((neighbor, iter(graph.neighbors(neighbor))))
                break
        else:
            stack.pop()
            vertex_idx = index[vertex]
            state[vertex_idx] = "finished"
            yield Step(
                state=tuple(state),
                highlights=(vertex_idx,),
                action="backtrack",
            )

    yield Step(state=tuple(state), highlights=(), action="done")
