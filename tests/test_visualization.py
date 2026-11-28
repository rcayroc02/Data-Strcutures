import pytest
from hypothesis import given
from hypothesis import strategies as st

from algolab.algorithms.sorting import bubble_sort_steps
from algolab.structures.bst import BinarySearchTree
from algolab.structures.graph import Graph
from algolab.visualization import (
    bst_to_dot,
    count_actions,
    graph_to_dot,
    parse_edges,
    parse_numbers,
)

# --- parse_numbers ---


def test_parse_numbers_basic() -> None:
    assert parse_numbers("5, 3,8 , -1") == [5, 3, 8, -1]


def test_parse_numbers_ignores_blank_entries() -> None:
    assert parse_numbers(" 1,, 2, ") == [1, 2]


@pytest.mark.parametrize("text", ["", "  ", ",,"])
def test_parse_numbers_empty(text: str) -> None:
    with pytest.raises(ValueError, match="at least one"):
        parse_numbers(text)


@pytest.mark.parametrize("text, bad", [("1, a, 3", "a"), ("2.5", "2.5"), ("1 2", "1 2")])
def test_parse_numbers_rejects_non_integers(text: str, bad: str) -> None:
    with pytest.raises(ValueError, match=f"'{bad}' is not an integer"):
        parse_numbers(text)


def test_parse_numbers_limit() -> None:
    assert parse_numbers("1,2,3", max_items=3) == [1, 2, 3]
    with pytest.raises(ValueError, match="at most 3"):
        parse_numbers("1,2,3,4", max_items=3)


@given(st.lists(st.integers(), min_size=1, max_size=50))
def test_parse_numbers_round_trip(values: list[int]) -> None:
    assert parse_numbers(", ".join(map(str, values))) == values


# --- parse_edges ---


def test_parse_edges_with_default_weight_and_comments() -> None:
    text = "# comment\nA B 4\n\nB C\nC A 2.5\n"
    assert parse_edges(text) == [("A", "B", 4.0), ("B", "C", 1.0), ("C", "A", 2.5)]


def test_parse_edges_empty() -> None:
    with pytest.raises(ValueError, match="at least one edge"):
        parse_edges("# only a comment\n\n")


@pytest.mark.parametrize("line", ["A", "A B 1 2"])
def test_parse_edges_wrong_field_count(line: str) -> None:
    with pytest.raises(ValueError, match="Line 2: expected"):
        parse_edges(f"X Y\n{line}")


def test_parse_edges_bad_weight() -> None:
    with pytest.raises(ValueError, match="Line 1: weight 'heavy' is not a number"):
        parse_edges("A B heavy")


@pytest.mark.parametrize("weight", ["nan", "inf", "-inf"])
def test_parse_edges_non_finite_weight(weight: str) -> None:
    with pytest.raises(ValueError, match="finite"):
        parse_edges(f"A B {weight}")


def test_parse_edges_limit() -> None:
    with pytest.raises(ValueError, match="at most 1 edges"):
        parse_edges("A B\nB C", max_edges=1)


# --- count_actions ---


def test_count_actions_prefix() -> None:
    steps = list(bubble_sort_steps([3, 1, 2]))
    # compare, swap, compare, swap, compare, done
    assert count_actions(steps, 0) == {"compare": 1}
    assert count_actions(steps, 3) == {"compare": 2, "swap": 2}
    assert count_actions(steps, len(steps) - 1)["done"] == 1
    assert count_actions(steps, 100) == count_actions(steps, len(steps) - 1)
    assert count_actions(steps, 0)["swap"] == 0


# --- graph_to_dot ---


def test_graph_to_dot_undirected() -> None:
    g: Graph[str] = Graph()
    g.add_edge("A", "B", 4)
    g.add_edge("B", "C", 1.5)
    dot = graph_to_dot(
        g,
        node_colors={"A": "green"},
        node_labels={"A": "d=0"},
        highlight_edges=frozenset({("B", "A")}),
    )
    assert dot.startswith("graph G {")
    assert '"A" [label="A\\nd=0", fillcolor="green"];' in dot
    assert '"C" [label="C", fillcolor="white"];' in dot
    # Highlighting matches either orientation in an undirected graph.
    assert '"A" -- "B" [label="4", color="red", penwidth=3];' in dot
    assert '"B" -- "C" [label="1.5"];' in dot
    assert dot.endswith("}")


def test_graph_to_dot_directed_highlight_is_one_way() -> None:
    g: Graph[str] = Graph(directed=True)
    g.add_edge("A", "B")
    dot = graph_to_dot(g, highlight_edges=frozenset({("B", "A")}))
    assert dot.startswith("digraph G {")
    assert '"A" -> "B" [label="1"];' in dot


def test_graph_to_dot_escapes_quotes() -> None:
    g: Graph[str] = Graph()
    g.add_vertex('say "hi"\\')
    assert '"say \\"hi\\"\\\\"' in graph_to_dot(g)


# --- bst_to_dot ---


def test_bst_to_dot_empty_tree() -> None:
    dot = bst_to_dot(BinarySearchTree[int]())
    assert "->" not in dot


def test_bst_to_dot_keeps_sides_with_placeholders() -> None:
    #     5
    #    /
    #   3
    #    \
    #     4
    tree = BinarySearchTree([5, 3, 4])
    dot = bst_to_dot(tree, node_colors={3: "orange"})
    assert 'n1 [label="3", fillcolor="orange"];' in dot
    assert "n0 -> n1;" in dot  # 5 -> 3 on the left ...
    assert "n0 -> n0R [style=invis];" in dot  # ... with an invisible right placeholder
    assert "n1 -> n1L [style=invis];" in dot  # 3 has only a right child
    assert "n1 -> n2;" in dot
    # The order of the out-edges encodes the side: left placeholder before 3 -> 4.
    assert dot.index("n1 -> n1L") < dot.index("n1 -> n2")
    assert "n2L" not in dot  # leaves get no placeholders


@given(st.lists(st.integers(-100, 100), max_size=40))
def test_bst_to_dot_has_one_visible_edge_per_child(values: list[int]) -> None:
    tree = BinarySearchTree(values)
    dot = bst_to_dot(tree)
    visible = [line for line in dot.splitlines() if "->" in line and "invis" not in line]
    assert len(visible) == max(len(tree) - 1, 0)
