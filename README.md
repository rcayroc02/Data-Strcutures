# algolab

[![CI](https://github.com/rcayroc02/Data-Strcutures/actions/workflows/ci.yml/badge.svg)](https://github.com/rcayroc02/Data-Strcutures/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)
![Coverage](https://img.shields.io/badge/coverage-99%25-brightgreen)
![mypy](https://img.shields.io/badge/mypy-strict-blue)
[![Ruff](https://img.shields.io/badge/code%20style-ruff-261230)](https://github.com/astral-sh/ruff)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://data-strcutures.streamlit.app/)

Data structures and algorithms implemented from scratch in modern, fully typed Python,
with **step-by-step tracing** so every algorithm can be visualized one comparison at a time.

- **Zero runtime dependencies**: everything is built on plain Python, from the linked list up.
- **Built on its own pieces**: `Stack` and `Queue` use `LinkedList`, the BST traversals use
  `Stack` and `Queue`, and Dijkstra uses the library's own `PriorityQueue`.
- **Iterative where it matters**: the BST and DFS never recurse, so a degenerate tree or a
  long path cannot hit Python's recursion limit.
- **Documented complexity**: every public function states its time and space cost.
- **Tested thoroughly**: 500+ tests, including property-based tests with Hypothesis
  that compare each algorithm against a reference implementation.

**[▶ Try the live visualizer](https://data-strcutures.streamlit.app/)**: no installation needed.

## Interactive visualizer

A Streamlit app replays any algorithm one step at a time, with previous / next buttons,
a step slider and autoplay at adjustable speed.

| View | What you see |
|---|---|
| 📊 Sorting | Bars colored by comparison, swap or write; live counters; complexity table |
| 🔍 Searching | Linear and binary search narrowing down on the target |
| 🕸️ Graphs | BFS, DFS and Dijkstra on your own edge list, with tentative and final distances |
| 🌳 Trees | The BST path of a search or insertion, node by node |
| ⏱️ Benchmarks | Measured running time against input size (e.g. bubble vs. merge sort) |

```bash
pip install -e ".[app]"
streamlit run app/streamlit_app.py
```

Invalid input (letters, malformed edges, negative weights for Dijkstra) is reported in the
page instead of crashing the app.

## Contents

| Module | What it includes |
|---|---|
| `algolab.structures.linked_list` | `LinkedList`: singly linked, with head and tail pointers |
| `algolab.structures.stack_queue` | `Stack` (LIFO) and `Queue` (FIFO), O(1) operations |
| `algolab.structures.heap` | `MinHeap` (O(n) heapify) and a stable `PriorityQueue` |
| `algolab.structures.bst` | `BinarySearchTree`: insert, delete, search, 4 traversals |
| `algolab.structures.graph` | `Graph`: weighted, directed or undirected adjacency list |
| `algolab.algorithms.searching` | Linear and binary search |
| `algolab.algorithms.sorting` | Bubble, insertion, selection, merge, quick and heap sort |
| `algolab.algorithms.traversal` | BFS, DFS and unweighted shortest path |
| `algolab.algorithms.shortest_path` | Dijkstra and path reconstruction |
| `algolab.visualization` | Input validation, step counters and Graphviz DOT output for the app |

### Complexity at a glance

| Algorithm | Best | Average | Worst | Extra space | Stable |
|---|---|---|---|---|---|
| Bubble sort | O(n) | O(n²) | O(n²) | O(1) | Yes |
| Insertion sort | O(n) | O(n²) | O(n²) | O(1) | Yes |
| Selection sort | O(n²) | O(n²) | O(n²) | O(1) | No |
| Merge sort | O(n log n) | O(n log n) | O(n log n) | O(n) | Yes |
| Quick sort ¹ | O(n) | O(n log n) | O(n²) | O(log n) | No |
| Heap sort | O(n log n) | O(n log n) | O(n log n) | O(1) | No |
| Binary search | O(1) | O(log n) | O(log n) | O(1) | — |
| BFS / DFS | — | O(V + E) | O(V + E) | O(V) | — |
| Dijkstra | — | O((V + E) log V) | O((V + E) log V) | O(V + E) | — |

¹ Three-way partition with a median-of-three pivot: linear when every element is equal,
and its stack depth stays O(log n) because it only recurses into the smaller side.

## Installation

Requires Python 3.12 or newer (the code uses PEP 695 generics).

```bash
git clone https://github.com/rcayroc02/Data-Strcutures.git
cd Data-Strcutures
pip install -e ".[dev]"
```

## Usage

### Data structures

```python
from algolab.structures.bst import BinarySearchTree
from algolab.structures.heap import PriorityQueue

tree = BinarySearchTree([8, 3, 10, 1, 6, 14])
list(tree)  # [1, 3, 6, 8, 10, 14]
list(tree.level_order())  # [8, 3, 10, 1, 6, 14]
tree.search_path(6)  # [8, 3, 6]
tree.height()  # 3

pq = PriorityQueue()
pq.push(2, "write tests")
pq.push(1, "fix bug")
pq.push(2, "refactor")  # same priority: comes out after "write tests" (FIFO)
pq.pop()  # (1, 'fix bug')
```

### Graphs and shortest paths

```python
from algolab.algorithms.shortest_path import dijkstra, reconstruct_path
from algolab.algorithms.traversal import bfs
from algolab.structures.graph import Graph

g = Graph()
g.add_edge("A", "B", 4)
g.add_edge("A", "C", 1)
g.add_edge("C", "B", 2)
g.add_edge("B", "D", 5)

list(bfs(g, "A"))  # ['A', 'B', 'C', 'D']
distances, previous = dijkstra(g, "A")
distances["D"]  # 8
reconstruct_path(previous, "A", "D")  # ['A', 'C', 'B', 'D']
```

### Step-by-step tracing

Every algorithm has a `*_steps` twin that runs the same logic and yields a
[`Step`](src/algolab/tracing.py) at each meaningful moment. Each step records the action,
a snapshot of the data and the indices involved. This is the data a visualizer animates.

```python
from algolab.algorithms.sorting import bubble_sort_steps

for step in bubble_sort_steps([3, 1, 2]):
    print(f"{step.action:<8} {step.state}  {step.description}")
```

```text
compare  (3, 1, 2)  Compare 3 and 1
swap     (1, 3, 2)  Swap them
compare  (1, 3, 2)  Compare 3 and 2
swap     (1, 2, 3)  Swap them
compare  (1, 2, 3)  Compare 1 and 2
done     (1, 2, 3)  Sorted
```

## Development

```bash
pytest                                       # run the test suite
pytest --cov=algolab --cov-report=term-missing
ruff check .                                 # lint, including Google-style docstrings
ruff format .                                # format
mypy                                         # strict type checking
```

CI runs all of these on Python 3.12 and 3.13 for every push to `main` and every pull
request. The build fails if coverage drops below 90%.

## Project layout

```text
src/algolab/
├── structures/      # LinkedList, Stack, Queue, MinHeap, PriorityQueue, BST, Graph
├── algorithms/      # searching, sorting, traversal, shortest_path
├── tracing.py       # the Step record yielded by every *_steps generator
├── visualization.py # UI-independent helpers used by the app
└── _types.py        # the Comparable protocol (anything with __lt__)
app/streamlit_app.py # the interactive visualizer
tests/               # pytest + Hypothesis property-based tests
```
