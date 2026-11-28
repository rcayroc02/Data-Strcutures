from dataclasses import dataclass

import pytest
from hypothesis import given
from hypothesis import strategies as st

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

SORTERS = {
    "bubble": (bubble_sort, bubble_sort_steps),
    "insertion": (insertion_sort, insertion_sort_steps),
    "selection": (selection_sort, selection_sort_steps),
    "merge": (merge_sort, merge_sort_steps),
    "quick": (quick_sort, quick_sort_steps),
    "heap": (heap_sort, heap_sort_steps),
}
STABLE = {"bubble", "insertion", "merge"}
FAST = {"merge", "quick", "heap"}
# los O(n log n); los O(n²) tardarían demasiado con 5000 elementos
CASES = [
    [],
    [1],
    [2, 1],
    [3, 3, 3],
    [5, 4, 3, 2, 1],
    [1, 2, 3],
    [-1, 5, 0, -7],
    [2, 1, 2, 1],
]

all_sorters = pytest.mark.parametrize("name", SORTERS)
all_cases = pytest.mark.parametrize("data", CASES)


@all_sorters
@all_cases
def test_matches_builtin_sorted(name, data):
    sort, _ = SORTERS[name]
    assert sort(data) == sorted(data)


@all_sorters
@all_cases
def test_does_not_mutate_input(name, data):
    sort, _ = SORTERS[name]
    original = list(data)
    sort(data)
    assert data == original


@all_sorters
@all_cases
def test_steps_end_sorted_and_marked_done(name, data):
    _, steps = SORTERS[name]
    result = list(steps(data))
    assert result[-1].action == "done"
    assert list(result[-1].state) == sorted(data)


@all_sorters
@all_cases
def test_steps_do_not_mutate_input(name, data):
    _, steps = SORTERS[name]
    original = list(data)
    list(steps(data))
    assert data == original


@all_sorters
def test_works_with_strings(name):
    sort, _ = SORTERS[name]
    assert sort(["pear", "apple", "fig"]) == ["apple", "fig", "pear"]


# ---------- Estabilidad ----------


@dataclass(frozen=True)
class Item:
    key: int
    tag: str

    def __lt__(self, other: "Item") -> bool:
        return self.key < other.key


@pytest.mark.parametrize("name", [n for n in SORTERS if n in STABLE])
def test_stable_sorts_keep_order_of_equal_keys(name):
    sort, _ = SORTERS[name]
    items = [Item(2, "a"), Item(1, "b"), Item(2, "c"), Item(1, "d")]

    assert [item.tag for item in sort(items)] == ["b", "d", "a", "c"]


# ---------- Pruebas basadas en propiedades (hypothesis) ----------


@all_sorters
@given(st.lists(st.integers()))
def test_property_matches_builtin_sorted(name, data):
    sort, _ = SORTERS[name]
    assert sort(data) == sorted(data)


@all_sorters
@given(st.lists(st.integers(), max_size=30))
def test_property_steps_end_sorted(name, data):
    _, steps = SORTERS[name]
    assert list(list(steps(data))[-1].state) == sorted(data)


@pytest.mark.parametrize("name", [n for n in SORTERS if n in FAST])
def test_large_degenerate_inputs_do_not_blow_up(name):
    sort, _ = SORTERS[name]

    assert sort([3] * 5000) == [3] * 5000
    assert sort(list(range(5000))) == list(range(5000))
    assert sort(list(range(5000, 0, -1))) == list(range(1, 5001))


@all_sorters
@given(st.lists(st.integers(min_value=0, max_value=3)))
def test_property_many_duplicates(name, data):
    sort, _ = SORTERS[name]
    assert sort(data) == sorted(data)


@all_sorters
@given(st.lists(st.integers(min_value=-5, max_value=5), max_size=30))
def test_property_steps_match_plain_version(name, data):
    sort, steps = SORTERS[name]
    assert list(list(steps(data))[-1].state) == sort(data)


@pytest.mark.parametrize("name", [n for n in SORTERS if n in STABLE])
@given(st.lists(st.integers(min_value=0, max_value=3), max_size=30))
def test_property_stable_sorts_keep_order(name, keys):
    sort, _ = SORTERS[name]
    items = [Item(key, str(index)) for index, key in enumerate(keys)]

    assert sort(items) == sorted(items)
