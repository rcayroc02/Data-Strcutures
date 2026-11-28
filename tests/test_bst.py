import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule

from algolab.structures.bst import BinarySearchTree

SAMPLE = [5, 3, 8, 1, 4, 7, 9]
#         5
#       /   \
#      3     8
#     / \   / \
#    1   4 7   9

DEPTH = 2000  # mayor que el límite de recursión de Python (unos 1000)


def balanced_order(lo: int, hi: int) -> list[int]:
    """Values of [lo, hi] ordered so inserting them builds a balanced tree."""
    if lo > hi:
        return []
    mid = (lo + hi) // 2
    return [mid, *balanced_order(lo, mid - 1), *balanced_order(mid + 1, hi)]


# =====================================================================
# Casos fijos
# =====================================================================


def test_empty_tree():
    tree: BinarySearchTree[int] = BinarySearchTree()

    assert len(tree) == 0
    assert not tree
    assert 1 not in tree
    assert tree.height() == 0
    assert list(tree) == []
    assert list(tree.preorder()) == []
    assert list(tree.postorder()) == []
    assert list(tree.level_order()) == []
    assert list(tree.edges()) == []
    assert tree.search_path(1) == []
    with pytest.raises(IndexError, match="empty"):
        tree.min()
    with pytest.raises(IndexError, match="empty"):
        tree.max()
    with pytest.raises(KeyError):
        tree.delete(1)


def test_insert_reports_whether_the_value_was_added():
    tree: BinarySearchTree[int] = BinarySearchTree()

    assert tree.insert(5) is True
    assert tree.insert(3) is True
    assert tree.insert(5) is False
    assert len(tree) == 2
    assert list(tree) == [3, 5]


def test_traversal_orders_on_a_known_tree():
    tree = BinarySearchTree(SAMPLE)

    assert list(tree.inorder()) == [1, 3, 4, 5, 7, 8, 9]
    assert list(tree.preorder()) == [5, 3, 1, 4, 8, 7, 9]
    assert list(tree.postorder()) == [1, 4, 3, 7, 9, 8, 5]
    assert list(tree.level_order()) == [5, 3, 8, 1, 4, 7, 9]
    assert list(tree) == list(tree.inorder())


def test_min_max_height_and_membership():
    tree = BinarySearchTree(SAMPLE)

    assert (tree.min(), tree.max()) == (1, 9)
    assert tree.height() == 3
    assert all(value in tree for value in SAMPLE)
    assert 6 not in tree


@pytest.mark.parametrize(
    ("target", "expected"),
    [(5, [5]), (4, [5, 3, 4]), (6, [5, 8, 7]), (0, [5, 3, 1]), (10, [5, 8, 9])],
)
def test_search_path(target, expected):
    assert BinarySearchTree(SAMPLE).search_path(target) == expected


def test_edges_in_level_order():
    edges = list(BinarySearchTree(SAMPLE).edges())

    assert edges == [(5, 3), (5, 8), (3, 1), (3, 4), (8, 7), (8, 9)]


def test_works_with_strings():
    tree = BinarySearchTree(["pear", "apple", "fig"])

    assert list(tree) == ["apple", "fig", "pear"]


def test_repr_shows_values_in_order():
    assert repr(BinarySearchTree([3, 1, 5])) == "BinarySearchTree([1, 3, 5])"
    assert repr(BinarySearchTree[int]()) == "BinarySearchTree([])"


# =====================================================================
# Borrado
# =====================================================================


@pytest.mark.parametrize("value", SAMPLE)
def test_delete_every_node_of_the_sample_tree(value):
    tree = BinarySearchTree(SAMPLE)

    tree.delete(value)

    assert list(tree) == sorted(set(SAMPLE) - {value})
    assert len(tree) == len(SAMPLE) - 1
    assert value not in tree


@pytest.mark.parametrize(
    ("values", "target", "expected"),
    [
        ([5, 3, 2], 3, [2, 5]),  # nodo con solo hijo izquierdo
        ([5, 8, 9], 8, [5, 9]),  # nodo con solo hijo derecho
        ([5, 3, 2], 5, [2, 3]),  # raíz con un solo hijo
    ],
)
def test_delete_node_with_one_child(values, target, expected):
    tree = BinarySearchTree(values)

    tree.delete(target)

    assert list(tree) == expected
    assert len(tree) == len(values) - 1


def test_delete_two_children_when_successor_is_the_direct_right_child():
    tree = BinarySearchTree([5, 2, 8, 9])

    tree.delete(5)

    assert list(tree) == [2, 8, 9]
    assert list(tree.preorder()) == [8, 2, 9]


def test_delete_two_children_when_successor_has_its_own_right_subtree():
    tree = BinarySearchTree([5, 2, 8, 6, 7])

    tree.delete(5)

    assert list(tree) == [2, 6, 7, 8]
    assert list(tree.preorder()) == [6, 2, 8, 7]  # el 7 no se perdió
    assert len(tree) == 4


def test_delete_last_element_then_reuse_the_tree():
    tree = BinarySearchTree([1])

    tree.delete(1)
    assert len(tree) == 0
    assert list(tree) == []

    tree.insert(2)
    assert list(tree) == [2]


def test_delete_missing_value_raises_and_changes_nothing():
    tree = BinarySearchTree(SAMPLE)

    with pytest.raises(KeyError):
        tree.delete(6)

    assert len(tree) == 7
    assert list(tree) == sorted(SAMPLE)


# =====================================================================
# Árbol degenerado frente a árbol balanceado
# =====================================================================


def test_degenerate_tree_has_linear_height():
    tree = BinarySearchTree(range(DEPTH))

    assert tree.height() == DEPTH


def test_balanced_insertion_order_has_logarithmic_height():
    tree = BinarySearchTree(balanced_order(0, 1022))

    assert len(tree) == 1023
    assert tree.height() == 10


def test_all_operations_survive_a_degenerate_tree():
    tree = BinarySearchTree(range(DEPTH))

    assert list(tree) == list(range(DEPTH))
    assert list(tree.preorder()) == list(range(DEPTH))
    assert list(tree.postorder()) == list(reversed(range(DEPTH)))
    assert list(tree.level_order()) == list(range(DEPTH))
    assert (tree.min(), tree.max()) == (0, DEPTH - 1)
    assert DEPTH - 1 in tree

    tree.delete(0)
    tree.delete(DEPTH - 1)
    assert len(tree) == DEPTH - 2


# =====================================================================
# Pruebas basadas en propiedades (hypothesis)
# =====================================================================


@given(st.lists(st.integers()))
def test_inorder_is_sorted_without_duplicates(items):
    tree = BinarySearchTree(items)

    assert list(tree) == sorted(set(items))
    assert len(tree) == len(set(items))


@given(st.lists(st.integers(-20, 20)), st.integers(-20, 20))
def test_membership_matches_a_list(items, probe):
    assert (probe in BinarySearchTree(items)) == (probe in items)


@given(st.lists(st.integers(-20, 20)))
def test_insert_return_value(items):
    tree = BinarySearchTree[int]()
    seen: set[int] = set()
    for item in items:
        assert tree.insert(item) == (item not in seen)
        seen.add(item)


@given(st.lists(st.integers(-20, 20)))
def test_every_traversal_visits_each_value_exactly_once(items):
    tree = BinarySearchTree(items)
    expected = sorted(set(items))

    for traversal in (tree.inorder, tree.preorder, tree.postorder, tree.level_order):
        assert sorted(traversal()) == expected


@given(st.lists(st.integers(-20, 20), min_size=1))
def test_first_inserted_value_is_the_root(items):
    tree = BinarySearchTree(items)

    assert next(tree.preorder()) == items[0]
    assert next(tree.level_order()) == items[0]
    assert list(tree.postorder())[-1] == items[0]


@given(st.lists(st.integers(-20, 20)))
def test_rebuilding_from_preorder_gives_the_same_shape(items):
    tree = BinarySearchTree(items)

    rebuilt = BinarySearchTree(tree.preorder())

    assert list(rebuilt.preorder()) == list(tree.preorder())


@given(st.lists(st.integers(-20, 20)))
def test_height_is_between_logarithmic_and_linear(items):
    tree = BinarySearchTree(items)
    n = len(tree)

    assert tree.height() <= n
    assert tree.height() >= n.bit_length()  # ceil(log2(n + 1))


@given(st.lists(st.integers(-20, 20)), st.lists(st.integers(-20, 20)))
def test_delete_many_values(items, to_delete):
    tree = BinarySearchTree(items)
    model = set(items)

    for value in to_delete:
        if value in model:
            tree.delete(value)
            model.remove(value)
        else:
            with pytest.raises(KeyError):
                tree.delete(value)

    assert list(tree) == sorted(model)
    assert len(tree) == len(model)


# =====================================================================
# Solo se usa <
# =====================================================================


class OnlyLt:
    def __init__(self, key: int) -> None:
        self.key = key

    def __lt__(self, other: "OnlyLt") -> bool:
        return self.key < other.key


def test_works_with_classes_that_only_define_lt():
    tree = BinarySearchTree[OnlyLt]()

    assert tree.insert(OnlyLt(2)) is True
    assert tree.insert(OnlyLt(1)) is True
    assert tree.insert(OnlyLt(2)) is False  # misma clave, detectada sin ==
    assert [item.key for item in tree] == [1, 2]

    tree.delete(OnlyLt(2))
    assert [item.key for item in tree] == [1]


# =====================================================================
# Máquina de estados contra un set
# =====================================================================


class BSTMachine(RuleBasedStateMachine):
    """Aplica operaciones aleatorias al árbol y a un set, y compara."""

    def __init__(self):
        super().__init__()
        self.real = BinarySearchTree[int]()
        self.model: set[int] = set()

    @rule(value=st.integers(-8, 8))
    def insert(self, value):
        assert self.real.insert(value) == (value not in self.model)
        self.model.add(value)

    @rule(value=st.integers(-8, 8))
    def delete(self, value):
        if value in self.model:
            self.real.delete(value)
            self.model.remove(value)
        else:
            with pytest.raises(KeyError):
                self.real.delete(value)

    @rule(value=st.integers(-8, 8))
    def contains(self, value):
        assert (value in self.real) == (value in self.model)

    @invariant()
    def same_contents_and_valid_shape(self):
        expected = sorted(self.model)
        assert list(self.real) == expected
        assert len(self.real) == len(self.model)
        assert sorted(self.real.preorder()) == expected
        assert sorted(self.real.postorder()) == expected
        assert sorted(self.real.level_order()) == expected
        if self.model:
            assert self.real.min() == min(self.model)
            assert self.real.max() == max(self.model)
            assert self.real.height() >= len(self.model).bit_length()
            assert self.real.height() <= len(self.model)


TestBSTAgainstSet = BSTMachine.TestCase
