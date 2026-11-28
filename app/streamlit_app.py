"""Step-by-step visualizer for algolab.

Run with:

    streamlit run app/streamlit_app.py

All parsing, counting and DOT generation lives in ``algolab.visualization`` so it
is unit tested and type checked; this file only lays out the interface.
"""

import random
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import streamlit as st
from matplotlib.figure import Figure

from algolab.algorithms.searching import (
    binary_search,
    binary_search_steps,
    linear_search,
    linear_search_steps,
)
from algolab.algorithms.shortest_path import dijkstra, dijkstra_steps, reconstruct_path
from algolab.algorithms.sorting import (
    bubble_sort,
    bubble_sort_steps,
    heap_sort,
    heap_sort_steps,
    insertion_sort,
    insertion_sort_steps,
    merge_sort,
    merge_sort_steps,
    quick_sort,
    quick_sort_steps,
    selection_sort,
    selection_sort_steps,
)
from algolab.algorithms.traversal import bfs_steps, dfs_steps
from algolab.structures.bst import BinarySearchTree
from algolab.structures.graph import Graph
from algolab.tracing import Step
from algolab.visualization import (
    bst_to_dot,
    count_actions,
    graph_to_dot,
    parse_edges,
    parse_numbers,
)

REPO_URL = "https://github.com/rcayroc02/Data-Strcutures"
MAX_ITEMS = 30  # keeps bubble/selection sort under ~1,000 steps
MAX_RANDOM = 25

# ----------------------------------------------------------------------
# Algorithm catalog: one entry per algorithm, so the UI never repeats code
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class Complexity:
    best: str
    average: str
    worst: str
    space: str
    stable: str = "—"


@dataclass(frozen=True)
class SortAlgorithm:
    steps: Callable[[Sequence[int]], Iterator[Step]]
    run: Callable[[Sequence[int]], list[int]]
    complexity: Complexity
    summary: str


@dataclass(frozen=True)
class SearchAlgorithm:
    steps: Callable[[Sequence[int], int], Iterator[Step]]
    run: Callable[[Sequence[int], int], int]
    complexity: Complexity
    needs_sorted: bool
    summary: str


@dataclass(frozen=True)
class GraphAlgorithm:
    steps: Callable[[Graph[str], str], Iterator[Step]]
    complexity: Complexity
    summary: str


SORTS: dict[str, SortAlgorithm] = {
    "Bubble sort": SortAlgorithm(
        bubble_sort_steps,
        bubble_sort,
        Complexity("O(n)", "O(n²)", "O(n²)", "O(1)", "Yes"),
        "Repeatedly swaps adjacent out-of-order pairs; stops early once a pass makes no swaps.",
    ),
    "Insertion sort": SortAlgorithm(
        insertion_sort_steps,
        insertion_sort,
        Complexity("O(n)", "O(n²)", "O(n²)", "O(1)", "Yes"),
        "Grows a sorted prefix, shifting larger elements right to insert each new one.",
    ),
    "Selection sort": SortAlgorithm(
        selection_sort_steps,
        selection_sort,
        Complexity("O(n²)", "O(n²)", "O(n²)", "O(1)", "No"),
        "Finds the minimum of the unsorted part and swaps it into place.",
    ),
    "Merge sort": SortAlgorithm(
        merge_sort_steps,
        merge_sort,
        Complexity("O(n log n)", "O(n log n)", "O(n log n)", "O(n)", "Yes"),
        "Sorts each half recursively, then merges the two sorted halves.",
    ),
    "Quick sort": SortAlgorithm(
        quick_sort_steps,
        quick_sort,
        Complexity("O(n)", "O(n log n)", "O(n²)", "O(log n)", "No"),
        "Three-way partition around a median-of-three pivot; recurses into the smaller side.",
    ),
    "Heap sort": SortAlgorithm(
        heap_sort_steps,
        heap_sort,
        Complexity("O(n log n)", "O(n log n)", "O(n log n)", "O(1)", "No"),
        "Builds a max-heap, then repeatedly moves the maximum to the end.",
    ),
}

SEARCHES: dict[str, SearchAlgorithm] = {
    "Linear search": SearchAlgorithm(
        linear_search_steps,
        linear_search,
        Complexity("O(1)", "O(n)", "O(n)", "O(1)"),
        needs_sorted=False,
        summary="Checks every element from left to right.",
    ),
    "Binary search": SearchAlgorithm(
        binary_search_steps,
        binary_search,
        Complexity("O(1)", "O(log n)", "O(log n)", "O(1)"),
        needs_sorted=True,
        summary="Halves the search range on every comparison. Requires sorted input.",
    ),
}

GRAPH_ALGORITHMS: dict[str, GraphAlgorithm] = {
    "Dijkstra": GraphAlgorithm(
        dijkstra_steps,
        Complexity("—", "O((V + E) log V)", "O((V + E) log V)", "O(V + E)"),
        "Settles vertices in order of distance using a priority queue (no negative weights).",
    ),
    "Breadth-first search": GraphAlgorithm(
        bfs_steps,
        Complexity("—", "O(V + E)", "O(V + E)", "O(V)"),
        "Visits vertices level by level using a queue.",
    ),
    "Depth-first search": GraphAlgorithm(
        dfs_steps,
        Complexity("—", "O(V + E)", "O(V + E)", "O(V)"),
        "Goes as deep as possible before backtracking, using a stack.",
    ),
}

DEFAULT_EDGES = """\
# source target weight
A B 4
A C 1
C B 2
B D 5
C D 8
C E 10
D E 2
D F 6
E F 2
"""

# Colors shared by every view.
BLUE = "#4C78A8"
ORANGE = "#F58518"
RED = "#E45756"
PURPLE = "#B279A2"
GREEN = "#54A24B"
YELLOW = "#F2CF5B"
LIGHT_GREEN = "#A8D5A2"
GREY = "#BAB0AC"
WHITE = "white"

ACTION_COLORS = {
    "compare": ORANGE,
    "swap": RED,
    "shift": PURPLE,
    "insert": PURPLE,
    "write": PURPLE,
    "found": GREEN,
}


# ----------------------------------------------------------------------
# Reusable widgets
# ----------------------------------------------------------------------


def step_player(num_steps: int, key: str, signature: object) -> int:
    """Draw first / previous / play / next controls plus a slider; return the step index.

    The current index lives in ``st.session_state`` under its own key (not the
    slider's), so the autoplay loop can advance it after the slider is drawn.
    It resets to 0 whenever ``signature`` (the algorithm and its input) changes.
    """
    idx_key, play_key, sig_key = f"{key}_idx", f"{key}_playing", f"{key}_sig"
    slider_key = f"{key}_slider"
    last = num_steps - 1

    if st.session_state.get(sig_key) != signature:
        st.session_state[sig_key] = signature
        st.session_state[idx_key] = 0
        st.session_state[play_key] = False
    st.session_state[idx_key] = min(st.session_state.get(idx_key, 0), last)

    def go_to(index: int) -> None:
        st.session_state[idx_key] = max(0, min(index, last))
        st.session_state[play_key] = False

    def toggle_play() -> None:
        if not st.session_state[play_key] and st.session_state[idx_key] >= last:
            st.session_state[idx_key] = 0  # replay from the start
        st.session_state[play_key] = not st.session_state[play_key]

    def from_slider() -> None:
        go_to(st.session_state[slider_key])

    index = st.session_state[idx_key]
    playing = st.session_state[play_key]
    cols = st.columns([1, 1, 1, 1, 6], vertical_alignment="bottom")
    cols[0].button("First", key=f"{key}_first", help="First step", on_click=go_to, args=(0,))
    cols[1].button(
        "Prev", key=f"{key}_prev", help="Previous step", on_click=go_to, args=(index - 1,)
    )
    cols[2].button(
        "Pause" if playing else "Play",
        key=f"{key}_play",
        help="Pause" if playing else "Play",
        on_click=toggle_play,
        type="primary",
    )
    cols[3].button("Next", key=f"{key}_next", help="Next step", on_click=go_to, args=(index + 1,))
    if last > 0:
        st.session_state[slider_key] = index
        cols[4].slider(f"Step (of {last})", 0, last, key=slider_key, on_change=from_slider)
    else:
        cols[4].caption("Only one step.")
    return index


def autoplay(key: str, num_steps: int) -> None:
    """Advance the player one step and rerun, if it is playing. Call this last."""
    idx_key, play_key = f"{key}_idx", f"{key}_playing"
    if not st.session_state.get(play_key):
        return
    if st.session_state[idx_key] >= num_steps - 1:
        st.session_state[play_key] = False
        return
    time.sleep(1 / st.session_state.get("speed", 4))
    st.session_state[idx_key] += 1
    st.rerun()


def complexity_panel(complexity: Complexity, summary: str) -> None:
    """Show the complexity table of the selected algorithm."""
    st.markdown("##### Complexity")
    st.caption(summary)
    rows = {
        "Best": complexity.best,
        "Average": complexity.average,
        "Worst": complexity.worst,
        "Extra space": complexity.space,
    }
    if complexity.stable != "—":
        rows["Stable"] = complexity.stable
    st.table({"Case": list(rows), "Cost": list(rows.values())}, hide_index=True)


def bar_chart(step: Step, labels: Sequence[str] | None = None) -> Figure:
    """Draw step.state as bars, coloring highlighted indices by the step's action."""
    values = step.state
    if step.action == "done":
        colors = [GREEN] * len(values)
    elif step.action == "not_found":
        colors = [GREY] * len(values)
    else:
        highlight = ACTION_COLORS.get(step.action, ORANGE)
        colors = [highlight if i in step.highlights else BLUE for i in range(len(values))]

    fig = Figure(figsize=(9, 3.6))
    ax = fig.subplots()
    bars = ax.bar(range(len(values)), values, color=colors)
    ax.bar_label(bars, labels=[str(v) for v in values], padding=2, fontsize=9)
    ax.set_xticks(range(len(values)), labels if labels is not None else range(len(values)))
    ax.tick_params(axis="x", labelsize=8)
    ax.set_yticks([])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.margins(y=0.15)
    fig.tight_layout()
    return fig


def numbers_input(key: str, default: str) -> list[int] | None:
    """Sidebar controls for a list of integers: typed by hand or random.

    Returns None (after showing an error) when the typed text is invalid.
    """
    source = st.sidebar.radio("Data", ["Custom", "Random"], horizontal=True, key=f"{key}_src")
    if source == "Random":
        size = st.sidebar.slider("Size", 3, MAX_RANDOM, 10, key=f"{key}_size")
        seed_key = f"{key}_seed"
        st.session_state.setdefault(seed_key, 0)
        if st.sidebar.button("New random data", key=f"{key}_shuffle"):
            st.session_state[seed_key] += 1
        rng = random.Random(f"{key}-{st.session_state[seed_key]}")
        return [rng.randint(1, 99) for _ in range(size)]

    raw = st.sidebar.text_input(
        "Numbers (comma separated)", default, key=f"{key}_raw", help=f"Up to {MAX_ITEMS} integers"
    )
    try:
        return parse_numbers(raw, max_items=MAX_ITEMS)
    except ValueError as error:
        st.error(f"Invalid input: {error}")
        return None


# ----------------------------------------------------------------------
# Views
# ----------------------------------------------------------------------


def sorting_view() -> None:
    name = st.sidebar.selectbox("Algorithm", list(SORTS), key="sort_algo")
    algorithm = SORTS[name]
    data = numbers_input("sort", "5, 3, 8, 1, 9, 2, 7, 4")
    st.header(name)
    if data is None:
        return

    steps = list(algorithm.steps(data))
    index = step_player(len(steps), "sort", (name, tuple(data)))
    step = steps[index]

    chart_col, info_col = st.columns([3, 1])
    with chart_col:
        st.markdown(f"**{step.action.capitalize()}**: {step.description}")
        st.pyplot(bar_chart(step))
        st.caption("Orange: compare · Red: swap · Purple: shift / write · Green: sorted")
    with info_col:
        counts = count_actions(steps, index)
        writes = counts["shift"] + counts["insert"] + counts["write"]
        st.markdown("##### So far")
        c1, c2 = st.columns(2)
        c1.metric("Comparisons", counts["compare"])
        c2.metric("Swaps" if writes == 0 else "Writes", counts["swap"] or writes)
        complexity_panel(algorithm.complexity, algorithm.summary)

    autoplay("sort", len(steps))


def searching_view() -> None:
    name = st.sidebar.selectbox("Algorithm", list(SEARCHES), key="search_algo")
    algorithm = SEARCHES[name]
    data = numbers_input("search", "4, 8, 15, 16, 23, 42, 50, 61, 77")
    target = int(st.sidebar.number_input("Target", value=42, step=1, key="search_target"))
    st.header(name)
    if data is None:
        return
    if algorithm.needs_sorted and data != sorted(data):
        data = sorted(data)
        st.info("Binary search needs sorted input, so the data was sorted first.")

    steps = list(algorithm.steps(data, target))
    index = step_player(len(steps), "search", (name, tuple(data), target))
    step = steps[index]

    chart_col, info_col = st.columns([3, 1])
    with chart_col:
        st.markdown(f"**{step.action.replace('_', ' ').capitalize()}**: {step.description}")
        st.pyplot(bar_chart(step))
    with info_col:
        st.markdown("##### So far")
        st.metric("Comparisons", count_actions(steps, index)["compare"])
        complexity_panel(algorithm.complexity, algorithm.summary)

    autoplay("search", len(steps))


def _describe_graph_step(step: Step, vertices: Sequence[str]) -> str:
    """Turn a graph Step (which has no description) into a sentence."""
    names = [vertices[i] for i in step.highlights]
    match step.action, names:
        case "discover", [v]:
            return f"Discover **{v}** and add it to the queue"
        case "visit", [v]:
            return f"Visit **{v}**"
        case "backtrack", [v]:
            return f"**{v}** has no unvisited neighbors: backtrack"
        case "skip", [v]:
            return f"Skip an outdated queue entry for **{v}** (already settled)"
        case "relax", [u, v]:
            distance = step.state[vertices.index(v)]
            return f"Relax edge **{u} → {v}**: best distance to {v} is now **{distance:g}**"
        case "done", _:
            return "Done"
    return step.action


def graph_view() -> None:
    name = st.sidebar.selectbox("Algorithm", list(GRAPH_ALGORITHMS), key="graph_algo")
    algorithm = GRAPH_ALGORITHMS[name]
    directed = st.sidebar.checkbox("Directed", value=False, key="graph_directed")
    raw = st.sidebar.text_area(
        "Edges (one per line: source target [weight])",
        DEFAULT_EDGES,
        height=220,
        key="graph_edges",
    )
    st.header(name)

    try:
        edges = parse_edges(raw)
    except ValueError as error:
        st.error(f"Invalid graph: {error}")
        return
    graph: Graph[str] = Graph(directed=directed)
    for source, target, weight in edges:
        graph.add_edge(source, target, weight)
    vertices = tuple(graph.vertices())
    start = st.sidebar.selectbox("Start vertex", vertices, key="graph_start")

    try:
        steps = list(algorithm.steps(graph, start))
    except ValueError as error:  # Dijkstra with a negative weight
        st.error(str(error))
        return

    index = step_player(len(steps), "graph", (name, directed, tuple(edges), start))
    step = steps[index]
    current = set(step.highlights)

    colors: dict[str, str] = {}
    labels: dict[str, str] = {}
    highlight_edges: frozenset[tuple[str, str]] = frozenset()
    if name == "Dijkstra":
        settled = {vertices[s.highlights[0]] for s in steps[: index + 1] if s.action == "visit"}
        for i, vertex in enumerate(vertices):
            distance = step.state[i]
            labels[vertex] = "d = ∞" if distance == float("inf") else f"d = {distance:g}"
            if vertex in settled:
                colors[vertex] = LIGHT_GREEN
            elif distance != float("inf"):
                colors[vertex] = YELLOW
        if step.action == "relax":
            u, v = (vertices[i] for i in step.highlights)
            highlight_edges = frozenset({(u, v)})
        legend = "Orange: current · Yellow: reached (tentative) · Green: settled · White: unreached"
    else:
        palette = {
            "queued": YELLOW,
            "active": YELLOW,
            "visited": LIGHT_GREEN,
            "finished": LIGHT_GREEN,
        }
        for i, vertex in enumerate(vertices):
            if step.state[i] in palette:
                colors[vertex] = palette[step.state[i]]
        legend = (
            "Orange: current · Yellow: in queue · Green: visited · White: unseen"
            if name == "Breadth-first search"
            else "Orange: current · Yellow: on the stack · Green: finished · White: unseen"
        )
    for i in current:
        colors[vertices[i]] = ORANGE

    graph_col, info_col = st.columns([3, 1])
    with graph_col:
        st.markdown(_describe_graph_step(step, vertices))
        st.graphviz_chart(graph_to_dot(graph, colors, labels, highlight_edges), width="stretch")
        st.caption(legend)
    with info_col:
        complexity_panel(algorithm.complexity, algorithm.summary)

    if name == "Dijkstra" and step.action == "done":
        distances, previous = dijkstra(graph, start)
        rows = []
        for vertex in vertices:
            path = reconstruct_path(previous, start, vertex)
            rows.append(
                {
                    "Vertex": vertex,
                    "Distance": f"{distances[vertex]:g}" if vertex in distances else "∞",
                    "Shortest path": " → ".join(path) if path else "unreachable",
                }
            )
        st.markdown("##### Shortest paths from " + start)
        st.dataframe(rows, hide_index=True)

    autoplay("graph", len(steps))


def tree_view() -> None:
    raw = st.sidebar.text_input(
        "Insert values (comma separated)", "50, 30, 70, 20, 40, 60, 80, 35, 65", key="tree_raw"
    )
    operation = st.sidebar.radio("Operation", ["Search", "Insert"], horizontal=True, key="tree_op")
    value = int(st.sidebar.number_input("Value", value=65, step=1, key="tree_value"))
    st.header("Binary search tree")

    try:
        values = parse_numbers(raw, max_items=MAX_ITEMS)
    except ValueError as error:
        st.error(f"Invalid input: {error}")
        return
    tree = BinarySearchTree(values)
    path = tree.search_path(value)
    found = value in tree

    # One step per node on the path, plus a final step showing the outcome.
    num_steps = len(path) + 1
    index = step_player(num_steps, "tree", (tuple(values), operation, value))
    shown = tree
    colors: dict[int, str] = {node: YELLOW for node in path[:index]}

    if index < len(path):
        node = path[index]
        colors[node] = ORANGE
        if value < node:
            message = f"{value} < {node}: go **left**"
        elif node < value:
            message = f"{value} > {node}: go **right**"
        else:
            message = f"{value} = {node}: **found**"
    elif found:
        colors[value] = GREEN
        message = (
            f"**{value}** found after {len(path)} comparisons"
            if operation == "Search"
            else f"**{value}** is already in the tree: nothing to insert (no duplicates)"
        )
    elif operation == "Search":
        if path:
            colors[path[-1]] = RED
            message = f"**{value}** is not in the tree: the search fell off at {path[-1]}"
        else:
            message = "The tree is empty"
    else:
        shown = BinarySearchTree([*values, value])
        colors[value] = GREEN
        side = "left" if path and value < path[-1] else "right"
        message = (
            f"Inserted **{value}** as the {side} child of {path[-1]}"
            if path
            else f"Inserted **{value}** as the root"
        )

    tree_col, info_col = st.columns([3, 1])
    with tree_col:
        st.markdown(message)
        st.graphviz_chart(bst_to_dot(shown, colors), width="stretch")
        st.caption("Orange: current · Yellow: visited · Green: found / inserted · Red: not found")
    with info_col:
        st.markdown("##### Tree")
        c1, c2 = st.columns(2)
        c1.metric("Size", len(shown))
        c2.metric("Height", shown.height())
        complexity_panel(
            Complexity("O(1)", "O(log n)", "O(n)", "O(1)"),
            "Search and insert cost O(h): O(log n) when balanced, O(n) for a chain.",
        )
    with st.expander("Traversals"):
        st.write("**In-order:**", ", ".join(map(str, shown.inorder())))
        st.write("**Pre-order:**", ", ".join(map(str, shown.preorder())))
        st.write("**Post-order:**", ", ".join(map(str, shown.postorder())))
        st.write("**Level-order:**", ", ".join(map(str, shown.level_order())))

    autoplay("tree", num_steps)


@st.cache_data(show_spinner=False)
def run_benchmark(
    names: tuple[str, ...], sizes: tuple[int, ...], repeats: int
) -> dict[str, list[float]]:
    """Return the best-of-repeats running time in milliseconds for each algorithm and size."""
    functions: dict[str, Callable[[Sequence[int]], Any]] = {
        name: SORTS[name].run for name in names if name in SORTS
    }
    if "Python sorted()" in names:
        functions["Python sorted()"] = sorted
    rng = random.Random(42)
    inputs = {n: [rng.randint(0, 10 * n) for _ in range(n)] for n in sizes}
    results: dict[str, list[float]] = {name: [] for name in functions}
    for name, function in functions.items():
        for n in sizes:
            best = float("inf")
            for _ in range(repeats):
                start = time.perf_counter()
                function(inputs[n])
                best = min(best, time.perf_counter() - start)
            results[name].append(best * 1000)
    return results


def benchmark_view() -> None:
    options = [*SORTS, "Python sorted()"]
    names = st.sidebar.multiselect(
        "Algorithms",
        options,
        default=["Bubble sort", "Insertion sort", "Merge sort", "Quick sort"],
        key="bench_algos",
    )
    max_n = st.sidebar.slider("Largest input", 200, 2000, 1000, step=200, key="bench_n")
    repeats = st.sidebar.slider("Repeats (best is kept)", 1, 5, 3, key="bench_repeats")
    log_scale = st.sidebar.checkbox("Logarithmic time axis", key="bench_log")
    st.header("Benchmarks")
    st.caption(
        "Running time on random integer lists. Quadratic sorts curve upward; "
        "O(n log n) sorts stay almost flat."
    )
    if not names:
        st.info("Pick at least one algorithm in the sidebar.")
        return

    sizes = tuple(range(max_n // 8, max_n + 1, max_n // 8))
    if not st.button("Run benchmark", type="primary"):
        st.info(f"Times {len(names)} algorithms on {len(sizes)} sizes up to n = {max_n}.")
        return
    with st.spinner("Timing…"):
        results = run_benchmark(tuple(names), sizes, repeats)

    fig = Figure(figsize=(9, 4.5))
    ax = fig.subplots()
    for name, times in results.items():
        ax.plot(sizes, times, marker="o", label=name)
    ax.set_xlabel("Input size (n)")
    ax.set_ylabel("Time (ms)")
    if log_scale:
        ax.set_yscale("log")
    ax.grid(alpha=0.3)
    ax.legend()
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)

    table = [
        {"Algorithm": name, **{f"n={n}": f"{t:.2f} ms" for n, t in zip(sizes, times, strict=True)}}
        for name, times in results.items()
    ]
    st.dataframe(table, hide_index=True)


# ----------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------

VIEWS: dict[str, Callable[[], None]] = {
    "Sorting": sorting_view,
    "Searching": searching_view,
    "Graphs": graph_view,
    "Trees": tree_view,
    "Benchmarks": benchmark_view,
}


def main() -> None:
    st.set_page_config(page_title="algolab · Algorithm Visualizer", layout="wide")
    st.sidebar.title("Algorithm Visualizer")
    view = st.sidebar.radio("View", list(VIEWS), key="view", label_visibility="collapsed")
    if view != "Benchmarks":
        # Drawn before the view so autoplay's st.rerun() never skips it (which would reset it).
        st.sidebar.slider("Playback speed (steps/s)", 1, 20, 4, key="speed")
    st.sidebar.divider()
    VIEWS[view]()
    st.sidebar.divider()
    st.sidebar.caption(f"Built from scratch with [algolab]({REPO_URL}).")


main()
